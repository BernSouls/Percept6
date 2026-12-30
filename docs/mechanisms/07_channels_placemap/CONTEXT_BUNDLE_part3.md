        jxy = float(np.mean(gx[y_min:y_max, x_min:x_max] * gy[y_min:y_max, x_min:x_max]))
        tr = jxx + jyy
        if tr > 1e-12:
            c2 = (jxx - jyy) / tr
            s2 = 2.0 * jxy / tr
            strength = min(1.0, math.hypot(c2, s2))
            surface[n24 + 1] = float(np.clip(1.0 - strength, 0.0, 1.0))
            surface[n24 + 2] = float(tr)
            surface[n24 + 3] = strength
            surface[n24 + 4] = c2 * sc2 + s2 * ss2
            surface[n24 + 5] = -c2 * ss2 + s2 * sc2
        else:
            surface[n24 + 1] = 1.0
    elif thetas:
        #: [AUDIT 3] axial fold phase CIRCULAR: the mean of (cos 2phi, sin
        #: 2phi) over nearby dense orientations -- no wrap-around at the
        #: 0/pi seam (raw radians averaged across it would).
        c2 = float(np.mean(np.cos(2.0 * np.asarray(thetas))))
        s2 = float(np.mean(np.sin(2.0 * np.asarray(thetas))))
        strength = math.hypot(c2, s2)                    # axial vector strength
        #: [v2.1] shrink by n/(n + ISOTROPY_SHRINK): one noisy node cannot
        #: force isotropy to 0.0.
        n_th = float(len(thetas))
        strength *= n_th / (n_th + ISOTROPY_SHRINK)
        surface[n24 + 1] = float(np.clip(1.0 - strength, 0.0, 1.0))   # isotropy
        acts = [float(n.activity) for n, nd in zip(nodes, near_d) if nd]
        surface[n24 + 2] = float(np.mean(acts)) if acts else 0.0
        surface[n24 + 3] = float(np.mean(cohs))
        #: canonical-frame double-angle orientation (-2*frame_angle)
        surface[n24 + 4] = c2 * sc2 + s2 * ss2             # canonical cos 2th
        surface[n24 + 5] = -c2 * ss2 + s2 * sc2            # canonical sin 2th
    else:
        surface[n24 + 1] = 1.0                            # no structure: isotropic
        #: fold slots stay 0.0 -- the absent sentinel (no direction claimed)

    # SURFACE [v2.2]: smooth-shading gradient magnitude + direction in the
    # Place's directed frame (slots 30..32), from the coarse L* gradient.
    if shade_grad is not None:
        sgx, sgy = shade_grad
        mx = float(np.mean(_pool(np.asarray(sgx, dtype=np.float64))))
        my = float(np.mean(_pool(np.asarray(sgy, dtype=np.float64))))
        cf, sf = math.cos(phi), math.sin(phi)
        lx = mx * cf + my * sf
        ly = -mx * sf + my * cf
        q = math.hypot(lx, ly)
        surface[n24 + 6] = q * float(place.extent)
        if q > 1e-12:
            surface[n24 + 7] = lx / q
            surface[n24 + 8] = ly / q

    # STRUCTURE: normalized object-centered position + local landmark density
    # + elongation.  [v2.2] slot 3 is the fraction of the view's graph/side-car
    # nodes lying inside this Place's support disk: len(loc) / N_total.  This
    # varies smoothly in [0, 1] even on dense ETH-80 patches (median ~123
    # nodes, where 1 - exp(-n) pegged at 1.0) and is NOT the tautological
    # fixed fraction of support_r.
    structure = np.zeros(STRUCTURE_DIM, dtype=np.float64)
    structure[0] = place.r_norm
    if structure_mode == "canonical_moments":
        th_canon = 2.0 * (place.theta - canonical_orientation)
        structure[1] = math.cos(th_canon)
        structure[2] = math.sin(th_canon)
    else:
        structure[1] = math.cos(place.theta)
        structure[2] = math.sin(place.theta)
    loc_all = graph_pts
    if side_pts is not None and len(side_pts):
        loc_all = np.vstack([graph_pts, side_pts]) if len(graph_pts) \
            else np.asarray(side_pts, dtype=np.float64)
    loc = loc_all[_near_mask(loc_all, x0, y0, support_r)]
    n_total_view = len(graph_pts) + (len(side_pts) if side_pts is not None
                                     else 0)
    if n_total_view >= 1:
        structure[3] = float(np.clip(len(loc) / float(n_total_view),
                                     0.0, 1.0))
    if len(loc) >= 2:
        if len(loc) >= 3:
            cov = np.cov((loc - loc.mean(axis=0)).T)
            ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
            structure[4] = float(np.clip(
                1.0 - (ev[1] / ev[0] if ev[0] > 1e-12 else 1.0), 0.0, 1.0))
    # Local organization: directional dispersion and radial alignment of
    # neighboring landmarks, not photometric or contour-energy histograms.
    offsets = loc - np.array([x0, y0])
    radii = np.linalg.norm(offsets, axis=1)
    #: NB: named rad_ok, NOT valid -- `valid` is the 2-D validity
    #: map parameter threaded to _structure_extended below; a local
    #: 1-D mask of the same name would shadow it (audit item S2.2-1).
    rad_ok = radii > 1e-6
    if np.count_nonzero(rad_ok) >= 2:
        directions = offsets[rad_ok] / radii[rad_ok, None]
        structure[5] = np.clip(1.0 - np.linalg.norm(directions.mean(axis=0)), 0, 1)
        radial = np.array([math.cos(place.theta), math.sin(place.theta)])
        structure[6] = np.mean((directions @ radial) ** 2)
    #: [Part 4 extended] STRUCTURE module appended at slot 7 (tangent
    #: hist 3x4 + opponent contour hists 4+4 + annulus valid/energy).
    _sxl = loc if len(loc_all) else loc_all
    structure[7:29] = _structure_extended(
        _sxl,
        (np.linalg.norm(_sxl - np.array([x0, y0]), axis=1)
         if len(_sxl) else np.zeros(0)),
        x0, y0, support_r, phi, gx, gy, chroma_grad, grad_mag,
        float(place.extent), grey.shape,
        valid=valid, valid_col=valid_col)
    return PlaceReadouts(place_id=place.place_id, boundary=tuple(boundary),
                         colour=tuple(colour), surface=tuple(surface),
                         structure=tuple(structure))


def _near_mask(pts: np.ndarray, x: float, y: float, r: float) -> np.ndarray:
    if not len(pts):
        return np.zeros(0, dtype=bool)
    return np.hypot(pts[:, 0] - x, pts[:, 1] - y) <= r


def _sidecar_positions(g) -> Tuple[List[int], np.ndarray]:
    """[v2.2] Higher-tier detection positions as a READ-ONLY side-car.

    Reads ``g.node_positions`` (every graph node's minted (x, y), populated by
    ``graph.build.build_graph`` from the ConceptGraph position map).  Never
    touches ``g.subgraph.anchor_of_node`` or any Stage 4/5 output.  Returns
    ``(sorted node ids, (N, 2) points)`` for every node with a finite
    position; an empty list/array when the graph carries no side-car.
    """
    raw = getattr(g, "node_positions", None) or {}
    sigs = getattr(g, "sigs", None)
    ids: List[int] = []
    pts: List[Tuple[float, float]] = []
    for u in sorted(raw, key=lambda k: int(k)):
        #: [v2.2 fix] pruned/stale ConceptGraph positions without a graph
        #: signature are skipped, so they never enter candidates as "sample".
        if sigs is not None and int(u) not in sigs:
            continue
        p = raw[u]
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            ids.append(int(u))
            pts.append((x, y))
    arr = (np.asarray(pts, dtype=np.float64).reshape(-1, 2) if pts
           else np.zeros((0, 2), dtype=np.float64))
    return ids, arr


def _presence(count: int) -> float:
    """[v2.2] Bounded saturated presence in [0, 1): 1 - exp(-count).

    Replaces the sparse-landmark fraction count/all_nodes, whose denominator
    was dominated by the dense field (a single corner read ~0.008 and never
    reached the old 0.25 trigger).
    """
    return float(1.0 - math.exp(-max(int(count), 0)))


def _graph_flags(g, near_ids: Sequence[int], *,
                 flag_mode: str = "kernel",
                                  place_xy: Optional[Tuple[float, float]] = None,
                 support_r: Optional[float] = None) -> Dict[str, float]:
    """Bounded corner/junction/termination presence + T/3D-vertex presence
+ SIGNED border ownership (M6).

    ``border_own`` is the strength-weighted MEAN signed ownership scalar of
    nearby BORDER_OWNERSHIP detections, decoded exactly as
    ``perception.ownership.ownership_signed`` does from the second quantized
    slot ``(bin + 0.5) / 8 * 2 - 1`` in [-1, 1].

    Exact convention (verified against perception/ownership.py and
    lenses/v2.py): the scalar is ENTITY-vs-NEIGHBOUR ownership of that
    detection (+1 = the detection's own entity/alpha is the figure side,
    -1 = its named neighbour in rho is the figure side), NOT a bearing in
    the Place's radial frame.  The signed bins are therefore the SAME
    scalar convention for every detection regardless of travel orientation,
    so averaging is well defined; strength weights (slot 3 bin centre) keep
    weak detections from dominating.  Opposite-valued detections legitimately
    cancel toward 0 (ambiguous/conflicting ownership).  0.0 = no detection
    nearby (absent sentinel).  This replaces the old unsigned PRESENCE
    fraction that made the figure-ground sign unrecoverable from readouts.

    [Finding F] ``corner`` reads ``class_ in {CORNER, CORNERPOINT}`` from
    the signature slots; those classes come from ``lenses.corner_lens``
    (wired by the graph writer), NOT from the Contour/Curve
    lenses, so a legitimate 0 stays 0.

    [v2.1 audit] junction SUBTYPE (T occlusion vs Y/L/Arrow 3D vertex) is
    read from ``s[0]`` = ``Detection.k``, because ``lenses/v2.py`` keeps
    the signature class_ as "JUNCTION" and carries the family in ``k``.
    ``s[1].class_`` is only a fallback for generic/synthetic signatures.
    """
    counts = {"corner": 0, "junction": 0, "border_own": 0, "n": 0,
              "bo_w": 0.0, "bo_sum": 0.0,
              "t_junction": 0, "vertex_junction": 0, "termination": 0}
    for u in near_ids:
        s = g.sigs.get(int(u))
        if s is None:
            continue
        counts["n"] += 1
        #: s = (Detection.k, TypedSignature): graph sigs store the lens NAME
        #: in s[0] (lenses/v2.py writes "T", "Y", "L", "Arrow", "Corner"
        #: as k, while s[1].class_ stays "JUNCTION" -- signature untouched).
        raw_k = str(s[0]).upper() if len(s) > 0 and s[0] is not None else ""
        cls = (str(getattr(s[1], "class_", "")).upper()
               if len(s) > 1 and s[1] is not None else "")
        #: family/corner/junction counts stay class_-based (backward compat:
        #: JunctionLens k="Corner" is still counted as junction, not corner).
        fam = _family(cls)
        if fam == "corner":
            counts["corner"] += 1
        elif fam == "junction":
            counts["junction"] += 1
        #: [v2.1 audit] subtype comes from Detection.k (s[0]); fall back to
        #: class_ only for generic/synthetic signatures that lack a subtype
        #: in k (e.g. older synthetic inputs with class_="T" etc.).
        subtype = raw_k if raw_k in (
            "T", "TJUNCTION", "Y", "L", "ARROW", "YJUNCTION",
            "LJUNCTION", "CORNER", "CORNERPOINT") else cls
        if subtype in ("T", "TJUNCTION"):
            counts["t_junction"] += 1
        elif subtype in ("Y", "L", "ARROW", "YJUNCTION", "LJUNCTION"):
            counts["vertex_junction"] += 1
        #: [v2.2] end-stopped / contour-termination cue (optional kind).
        if cls in ("ENDSTOPPED", "ENDSTOPPEDCELL") or raw_k in (
                "ENDSTOPPED", "ENDSTOPPEDCELL", "ENDSTOP"):
            counts["termination"] += 1
        if cls == "BORDER_OWNERSHIP":
            q = tuple(getattr(s[1], "quantized", ()) or ())
            if len(q) >= 2:
                signed = (float(q[1]) + 0.5) / 8.0 * 2.0 - 1.0
                strength = ((float(q[3]) + 0.5) / 8.0
                            if len(q) >= 4 else 1.0)
                counts["bo_sum"] += signed * strength
                counts["bo_w"] += strength
    #: [Build C1] observation-owned junction geometry side-cars.  The graph
    #: minted T-junction contact points and Y/L/ARROW vertex junctions are
    #: read-only positions (not anchor_of_node entries); count the ones whose
    #: contact lies inside this Place's support disk.  Existing synthetic
    #: callers omit place_xy/support_r and keep the signature-only counts.
    if place_xy is not None and support_r is not None:
        sr = float(support_r)
        if math.isfinite(sr) and sr >= 0.0:
            px, py = float(place_xy[0]), float(place_xy[1])
            for rec in getattr(g, "t_junction_positions", ()) or ():
                try:
                    tx, ty = float(rec[0]), float(rec[1])
                except (TypeError, ValueError, IndexError):
                    continue
                if (math.isfinite(tx) and math.isfinite(ty)
                        and math.hypot(tx - px, ty - py) <= sr):
                    counts["t_junction"] += 1
                    counts["junction"] += 1
            for rec in getattr(g, "vertex_junction_positions", ()) or ():
                try:
                    subtype = str(rec[0]).upper()
                    vx, vy = float(rec[1]), float(rec[2])
                except (TypeError, ValueError, IndexError):
                    continue
                if subtype not in ("Y", "L", "ARROW"):
                    continue
                if (math.isfinite(vx) and math.isfinite(vy)
                        and math.hypot(vx - px, vy - py) <= sr):
                    counts["vertex_junction"] += 1
                    counts["junction"] += 1
    bw = counts["bo_w"]
    def _pres(cnt: int) -> float:
        if flag_mode == "soft":
            return float(1.0 - math.exp(-0.25 * max(int(cnt), 0)))
        return _presence(cnt)
    # [Part 4] separate_border_own encoding DELETED (legacy v2-era
    # shift to [0.33, 1.0]); signed [-1, +1] ownership is the sole form.
    bo_val = (counts["bo_sum"] / bw) if bw > 1e-12 else 0.0
    return {"corner": _pres(counts["corner"]),
            "junction": _pres(counts["junction"]),
            "t_junction": _pres(counts["t_junction"]),
            "vertex_junction": _pres(counts["vertex_junction"]),
            "termination": _pres(counts["termination"]),
            "border_own": bo_val}


def _oriented_energy_hist(gx, gy, x: float, y: float, support_r: float,
                          n_bins: int = ORIENT_BINS, *,
                          phi: float = 0.0,
                          mode: str = "hist8") -> np.ndarray:
    """[v2.2] Compact axial oriented-energy histogram over the Place support.

    Samples every pixel inside the support disk, bins the AXIAL gradient
    orientation (mod pi) into ``n_bins`` and weights by gradient magnitude.
    ``phi`` rotates the gradient orientation into the Place's DIRECTED frame
    (``ang = (atan2(gy, gx) - phi) % pi``), so rotating the object rotates the
    histogram with it instead of moving all energy to other bins.  The bins
    sum to 1 when any energy is present, else all zero (absent sentinel).

    ``mode="fourier"`` computes rotation-invariant angular Fourier magnitudes
    |sum E_m e^{i 2 k theta_m}| for k=1..4 in slots 0..3 (zeros elsewhere).
    """
    out = np.zeros(int(n_bins), dtype=np.float64)
    if gx is None or gy is None:
        return out
    h, w = gx.shape[:2]
    r = max(float(support_r), 0.5)
    x0 = max(0, int(math.floor(x - r)))
    x1 = min(w, int(math.ceil(x + r)) + 1)
    y0 = max(0, int(math.floor(y - r)))
    y1 = min(h, int(math.ceil(y + r)) + 1)
    if x1 <= x0 or y1 <= y0:
        return out
    yy, xx = np.mgrid[y0:y1, x0:x1]
    mask = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
    if not mask.any():
        return out
    gxm = np.asarray(gx[y0:y1, x0:x1], dtype=np.float64)[mask]
    gym = np.asarray(gy[y0:y1, x0:x1], dtype=np.float64)[mask]
    mag = np.hypot(gxm, gym)
    total = float(mag.sum())
    if total <= 1e-12:
        return out
    if mode == "fourier":
        ang = np.arctan2(gym, gxm) % math.pi
        for k in range(1, min(5, int(n_bins) + 1)):
            c_k = float(np.sum(mag * np.cos(2.0 * k * ang)))
            s_k = float(np.sum(mag * np.sin(2.0 * k * ang)))
            out[k - 1] = math.hypot(c_k, s_k) / total
        return out
    ang = (np.arctan2(gym, gxm) - float(phi)) % math.pi
    idx = np.clip((ang / math.pi * int(n_bins)).astype(np.int64),
                  0, int(n_bins) - 1)
    hist = np.bincount(idx, weights=mag, minlength=int(n_bins)).astype(float)
    return hist / total


def _nearest_dense_chroma(dense_pts: np.ndarray, nodes, x: float,
                          y: float) -> Tuple[float, float, float]:
    """[Finding G] AXIAL chroma-EDGE orientation, double-angle encoding:
    ``(cos 2*theta_c, sin 2*theta_c, coherence)``.  This is the local chroma
    edge orientation (not a hue angle); it is rotated into the Place frame by
    the caller.

    ``perception/local_difference`` emits ``theta_c_c`` as an axial angle in
    ``[0, pi)`` (``0.5 * atan2(...) % pi`` -- an orientation LINE has no
    head).  Encoding it with ``(cos theta, sin theta)`` treated it as a
    directed angle: the 0/pi seam produced a false sign flip, and the hue
    histogram downstream could only ever fill half its bins.  The doubled
    angle lives on the 2*pi-periodic double cover, so the seam is smooth.
    ``(0, 0, 0)`` when no chroma exists (absent sentinel)."""
    if not len(dense_pts) or not len(nodes):
        return (0.0, 0.0, 0.0)
    d = np.hypot(dense_pts[:, 0] - x, dense_pts[:, 1] - y)
    k = int(np.argmin(d))
    ch = getattr(nodes[k], "chroma", None)
    if ch is None:
        return (0.0, 0.0, 0.0)
    th = float(ch[0])
    return (math.cos(2.0 * th), math.sin(2.0 * th), float(ch[1]))


def _pooled_chroma_orientation(chroma_grad, xs, ys, valid_col=None
                               ) -> Tuple[float, float, float]:
    """[S2.2-5] Zero-Gabor fallback for `_nearest_dense_chroma`:
    dominant Lab-opponent gradient orientation pooled (Di Zenzo
    tensor over both opponent channels) at the place's sample
    sites.  Returns the same contract -- ``(cos 2*theta, sin 2*theta,
    coherence)`` with theta the axial dominant chroma-EDGE (tangent)
    direction, matching the dense-bank marginal's convention, and
    coherence ``(lam1-lam2)/(lam1+lam2)`` in [0, 1]
    -- or ``(0, 0, 0)`` (the absent sentinel) when the pooled
    chroma gradient energy vanishes.

    [S2.2-17] ``valid_col`` gates the pooled sites (bilinear-sampled
    validity >= 0.5, same rule as the STRUCTURE luminance landmarks):
    clipped/shadow sites contribute no gradient energy, so a chroma
    edge that exists only inside invalid territory abstains instead
    of reporting an orientation.  ``None`` keeps the legacy
    ungated pooling for direct callers."""
    gxa, gya, gxb, gyb = chroma_grad
    ax = _sample(gxa, xs, ys)
    ay = _sample(gya, xs, ys)
    bx = _sample(gxb, xs, ys)
    by = _sample(gyb, xs, ys)
    if valid_col is not None:
        _w = _sample(np.asarray(valid_col, dtype=np.float64), xs, ys)
        _w = (_w >= 0.5).astype(np.float64)
        ax = ax * _w
        ay = ay * _w
        bx = bx * _w
        by = by * _w
    jxx = float((ax * ax + bx * bx).sum())
    jxy = float((ax * ay + bx * by).sum())
    jyy = float((ay * ay + by * by).sum())
    tr = jxx + jyy
    disc = math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
    if tr <= 1e-12 or disc <= 1e-12:
        return (0.0, 0.0, 0.0)
    #: the dense-bank convention is EDGE-TANGENT aligned (verified
    #: empirically against full builds: the gradient-aligned double
    #: angle anti-correlates, median dot -0.67, n=60 matched places);
    #: negating rotates psi by pi/2 onto the tangent axis.
    return (-(jxx - jyy) / disc, -2.0 * jxy / disc, min(1.0, disc / tr))


# --------------------------------------------------------------------- gates

def active_anchors(path: str,
                   region: Optional[Sequence[float]] = None) -> np.ndarray:
    """The coverage population: in-core graph + dense-field anchors (no mask).

    ``region`` (fovea) filters the population exactly as ``build_place_map``
    does, so coverage at a ROI is measured only against in-ROI anchors.
    """
    from matching.m70.frontend import load_view

    view = load_view(path)
    g, field = view.graph, view.fields.dense
    anchors_u = getattr(g.subgraph, "anchor_of_node", {}) or {}
    graph_pts = np.asarray([(float(a[0]), float(a[1]))
                            for a in anchors_u.values()], dtype=np.float64)
    #: [Phase B/Addendum-2] mirror exclude proposals from the frame
    _b2_prop2 = getattr(g, "b2_proposers", None) or {}
    _b2_str2 = {str(k) for k in _b2_prop2}
    if _b2_str2 and len(graph_pts):
        _fm2 = np.array([str(u) not in _b2_str2 for u in anchors_u])
        frame_pts2 = (graph_pts[_fm2] if _fm2.any() else graph_pts)
    else:
        frame_pts2 = graph_pts
    if region is not None:
        if len(graph_pts):
            _inreg = _in_region(graph_pts, region)
            graph_pts = graph_pts[_inreg]
            frame_pts2 = frame_pts2[_in_region(frame_pts2, region)]
            # [Cleanup-3] region may hold ONLY b2_proposers: the
            # frame subset empties while graph_pts survives ->
            # fall back to graph_pts (mirrors the _fm2.any()
            # fallback above and build_place_map), never feed an
            # empty cloud to object_frame (ValueError).
            if not len(frame_pts2):
                frame_pts2 = graph_pts
    #: [Build C1] mirror build_place_map's pixel-level figure frame whenever
    #: the view supplies one, so gate coverage is measured against the same
    #: active core the builder used.
    fig_map, uniform_border = figure_weight_map(view.fields.image)
    pf = _pixel_figure_frame(view.fields.image, fig_map, uniform_border,
                             region=region)
    if pf is not None:
        centroid, _extent, core_r, _seed = pf
    elif uniform_border and len(frame_pts2):
        #: [Audit] mirror build_place_map:992's soft-figure weighted
        #: frame on a uniform border (same fig_map weights), so the
        #: coverage core matches the builder's active core instead of
        #: the unweighted object_frame.
        _fw = np.clip(_sample(fig_map, frame_pts2[:, 0], frame_pts2[:, 1]),
                      0.0, 1.0)
        centroid, _extent, core_r = _weighted_object_frame(frame_pts2, _fw)
    else:
        centroid, _extent, core_r = object_frame(frame_pts2)
    graph_pts = graph_pts[np.linalg.norm(graph_pts - centroid, axis=1)
                          <= core_r]
    dense_pts = np.asarray([(float(n.x), float(n.y))
                            for n in getattr(field, "nodes", ())],
                           dtype=np.float64).reshape(-1, 2)
    if len(dense_pts):
        if region is not None:
            dense_pts = dense_pts[_in_region(dense_pts, region)]
        dense_pts = dense_pts[np.linalg.norm(dense_pts - centroid, axis=1)
                              <= core_r]
    return (np.vstack([graph_pts, dense_pts]) if len(dense_pts) else graph_pts)


def coverage(pm: PlaceMap, anchors: np.ndarray) -> float:
    """Fraction of active anchors within a Place's support disk."""
    if not len(anchors):
        return 1.0
    covered = _covered_mask([(float(p.anchor[0]), float(p.anchor[1]))
                             for p in pm.places], anchors, pm.support_radius)
    return float(covered.mean())


def count_variation(counts: Sequence[int]) -> float:
    """Max deviation from the mean Place count, as a fraction (gate <= 0.20)."""
    if not len(counts):
        raise ValueError("no view counts")
    arr = np.asarray(counts, dtype=np.float64)
    mean = float(arr.mean())
    if mean <= 0.0:
        raise ValueError("mean count must be > 0")
    return float(np.max(np.abs(arr - mean)) / mean)


def map_gates(pm: PlaceMap, anchors: np.ndarray) -> Dict[str, Any]:
    """The Item-2 gate report for one view (coverage, size, dims, frame)."""
    cov = coverage(pm, anchors)
    taus = np.asarray([p.frame_angle for p in pm.places])
    #: [M4] observed dims come from THIS map's readouts (not the contract
    #: dict): a truncated vector is then visible as dims != READOUT_DIMS
    #: instead of being masked by echoing the contract back.
    observed = (dict(pm.readouts[0].dims) if pm.readouts else {})
    expected = (CT.readout_dims_for(CT.descriptor_version_of_readouts(pm.readouts))
                if pm.readouts else READOUT_DIMS)
    return {
        "view_id": pm.view_id,
        "n_places": len(pm.places),
        "coverage": cov,
        "coverage_ok": cov >= COVERAGE_GATE,
        "size_ok": PLACE_MIN <= len(pm.places) <= PLACE_MAX,
        "dims": observed,
        "dims_ok": bool(pm.readouts) and all(r.dims == expected
                                             for r in pm.readouts),
        "frame_directed_ok": bool(np.all((taus >= 0.0) & (taus < TWO_PI))),
    }

```

### `matching/m70/contracts.py:38-38` — const `COLOUR_CONSTANCY_MODES`

```python
COLOUR_CONSTANCY_MODES = ("none", "grey_world", "retinex", "border_illuminant")
```

### `matching/m70/contracts.py:556-602` — class `ChannelGeometry`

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

### `matching/m70/contracts.py:502-552` — class `GeometryEdge`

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

### `matching/m70/contracts.py:46-46` — const `KERNEL_MODE`

```python
KERNEL_MODE: str = "per_dim"
```

### `matching/m70/contracts.py:45-45` — const `KERNEL_MODES`

```python
KERNEL_MODES: Tuple[str, ...] = ("per_dim", "legacy")
```

### `matching/m70/contracts.py:328-447` — class `Place`

```python
class Place:
    """One local Patch-Place in one view (Item 2's unit of shared identity)."""
    place_id: str
    view_id: str                    # f"{object_id}:{view_index}"
    object_id: str
    landmark: str                   # one of LANDMARK_FAMILIES
    anchor: Tuple[float, float]     # pixel (x, y) in the view image
    centroid: Tuple[float, float]   # perception-derived object centroid (pixel)
    extent: float                   # active-object extent scale (px), > 0
    frame_angle: float              # DIRECTED frame axis, canonical [0, 2*pi)
    r_norm: float                   # object-centered radius, r/extent, >= 0
    theta: float                    # object-centered angle in the directed frame, [0, 2*pi)
    curvature_norm: float           # scale-normalized supporting curvature
    n_rings: int                    # polar rings in the patch support
    n_sectors: int                  # angular sectors per ring
    #: [v2 / future fovea+3D hook] optional depth slot for the planned
    #: motion-grouped sparse constellation (x, y, z, sigma_z).  Defaults are
    #: inert 0.0: no 2D readout reads them yet, and no 3D machinery exists.
    #:
    #: [M70 Pack 1] ``observable_z`` is the observability gate for those
    #: slots.  HAZARD: ``z = 0.0`` alone is a SENTINEL for "never lifted",
    #: never a measurement of zero depth -- a reader MUST gate on
    #: ``observable_z`` (set True only by a lift whose Depth.observable was
    #: True) before trusting ``z`` / ``sigma_z``.  The default False keeps
    #: every pre-Pack-1 dict / JSON / frozen artifact loading unchanged
    #: (``from_dict`` reads the key with a False fallback, schema unchanged).
    z: float = 0.0
    sigma_z: float = 0.0
    observable_z: bool = False
    #: [Build A2] mask-free soft figure-ground weight in [0, 1].  1.0 means
    #: the figure gate abstained (cluttered / non-uniform backdrop) or the
    #: Place is fully figure; 0.0 means backdrop. Never a hard delete.
    figure_weight: float = 1.0
    #: [Build F2] boundary side-car flags carried on the Place for v2 edges
    #: (corner/junction/border_own/t_junction/vertex_junction/termination).
    #: Empty for v1 so the v1 serialized schema is byte-identical.
    edge_flags: Tuple[Tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        for name in ("place_id", "view_id", "object_id"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        if self.landmark not in LANDMARK_FAMILIES:
            raise ValueError("landmark %r not in %r" % (self.landmark, LANDMARK_FAMILIES))
        object.__setattr__(self, "anchor", _f2(self.anchor, "anchor"))
        object.__setattr__(self, "centroid", _f2(self.centroid, "centroid"))
        ext = _finite(self.extent, "extent")
        if ext <= 0.0:
            raise ValueError("extent must be > 0, got %r" % (ext,))
        object.__setattr__(self, "extent", ext)
        object.__setattr__(self, "frame_angle", _mod2pi(self.frame_angle, "frame_angle"))
        r = _finite(self.r_norm, "r_norm")
        if r < 0.0:
            raise ValueError("r_norm must be >= 0, got %r" % (r,))
        object.__setattr__(self, "r_norm", r)
        object.__setattr__(self, "theta", _mod2pi(self.theta, "theta"))
        object.__setattr__(self, "curvature_norm", _finite(self.curvature_norm,
                                                           "curvature_norm"))
        z = _finite(self.z, "z")
        sz = _finite(self.sigma_z, "sigma_z")
        if sz < 0.0:
            raise ValueError("sigma_z must be >= 0, got %r" % (sz,))
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "sigma_z", sz)
        if not isinstance(self.observable_z, bool):
            raise ValueError("observable_z must be a JSON boolean")
        if self.observable_z and (not math.isfinite(z) or not math.isfinite(sz)
                                  or sz <= 0.0):
            raise ValueError("observable depth requires finite z and sigma_z > 0")
        fw = _finite(self.figure_weight, "figure_weight")
        if fw < 0.0 or fw > 1.0:
            raise ValueError("figure_weight must be in [0, 1], got %r" % (fw,))
        object.__setattr__(self, "figure_weight", fw)
        flags = tuple((str(k), _finite(v, "edge_flags"))
                      for k, v in (self.edge_flags or ()))
        object.__setattr__(self, "edge_flags", flags)
        for name in ("n_rings", "n_sectors"):
            n = int(getattr(self, name))
            if n < 1:
                raise ValueError("%s must be >= 1, got %r" % (name, getattr(self, name)))
            object.__setattr__(self, name, n)

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "schema": SCHEMA_PLACE, "place_id": self.place_id, "view_id": self.view_id,
            "object_id": self.object_id, "landmark": self.landmark,
            "anchor": list(self.anchor), "centroid": list(self.centroid),
            "extent": self.extent, "frame_angle": self.frame_angle,
            "r_norm": self.r_norm, "theta": self.theta,
            "curvature_norm": self.curvature_norm,
            "n_rings": self.n_rings, "n_sectors": self.n_sectors,
            "z": self.z, "sigma_z": self.sigma_z,
            "observable_z": self.observable_z,
            "figure_weight": self.figure_weight,
        }
        #: v1 keeps the exact old serialization; v2 side-car flags are added
        #: only when present (atomic v2 metadata, no v1 schema break).
        if self.edge_flags:
            out["edge_flags"] = [[k, float(v)] for k, v in self.edge_flags]
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Place":
        _schema(d, SCHEMA_PLACE)
        return cls(place_id=d["place_id"], view_id=d["view_id"], object_id=d["object_id"],
                   landmark=d["landmark"], anchor=tuple(d["anchor"]),
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   frame_angle=d["frame_angle"], r_norm=d["r_norm"], theta=d["theta"],
                   curvature_norm=d["curvature_norm"], n_rings=int(d["n_rings"]),
                   n_sectors=int(d["n_sectors"]), z=float(d.get("z", 0.0)),
                   sigma_z=float(d.get("sigma_z", 0.0)),
                   #: Older schema-v3 artifacts may omit this field.
                   observable_z=(d.get("observable_z", False)
                                 if isinstance(d.get("observable_z", False), bool)
                                 else (_ for _ in ()).throw(ValueError(
                                     "observable_z must be a JSON boolean"))),
                   figure_weight=float(d.get("figure_weight", 1.0)),
                   edge_flags=tuple((str(k), float(v)) for k, v in
                                    (d.get("edge_flags") or ())))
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

### `matching/m70/contracts.py:451-498` — class `PlaceReadouts`

```python
class PlaceReadouts:
    """The four separable per-Place channel readout vectors (Item 2 defines dims)."""
    place_id: str
    boundary: Tuple[float, ...]
    colour: Tuple[float, ...]
    surface: Tuple[float, ...]
    structure: Tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.place_id, str) or not self.place_id:
            raise ValueError("place_id must be a non-empty string")
        object.__setattr__(self, "boundary", _flist(self.boundary, "boundary"))
        object.__setattr__(self, "colour", _flist(self.colour, "colour"))
        object.__setattr__(self, "surface", _flist(self.surface, "surface"))
        object.__setattr__(self, "structure", _flist(self.structure, "structure"))

    def channel(self, name: str) -> Tuple[float, ...]:
        """The one separable readout vector for ``name`` (no cross-channel view)."""
        if name not in CHANNELS:
            raise KeyError("unknown channel %r" % (name,))
        return getattr(self, name.lower())

    @property
    def dims(self) -> Dict[str, int]:
        return {c: len(getattr(self, c.lower())) for c in CHANNELS}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_READOUTS, "place_id": self.place_id,
                **{c.lower(): list(getattr(self, c.lower())) for c in CHANNELS}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceReadouts":
        _schema(d, SCHEMA_READOUTS)
        out = cls(place_id=d["place_id"], boundary=tuple(d.get("boundary", ())),
                  colour=tuple(d.get("colour", ())), surface=tuple(d.get("surface", ())),
                  structure=tuple(d.get("structure", ())))
        #: [Finding B] deserialization must not silently default missing /
        #: short vectors to (): the channel contract is READOUT_DIMS and
        #: [Build F] also accepts the clean v2 descriptor layout.
        dims = {ch: len(getattr(out, ch.lower())) for ch in CHANNELS}
        try:
            descriptor_version_for_dims(dims)
        except ValueError:
            bad = {ch: dims[ch] for ch in CHANNELS
                   if dims[ch] != READOUT_DIMS[ch]}
            raise ValueError("PlaceReadouts dims violate v1/v2 contracts: %r "
                             "(v1 expected %r)" % (bad, READOUT_DIMS))
        return out
```

### `matching/m70/contracts.py:86-86` — const `READOUT_DIMS`

```python
READOUT_DIMS: Dict[str, int] = READOUT_DIMS_V1
```

### `matching/m70/contracts.py:138-158` — const `READOUT_SCALES`

```python
READOUT_SCALES: Dict[str, Tuple[float, ...]] = {
    "BOUNDARY": (3.0225, 3.1227, 3.2103, 3.1160, 3.1035, 3.2569, 3.1990, 3.0398, 2.6903, 2.8058, 3.1060, 3.1409, 3.1485, 2.9468, 2.8301, 2.6746, 2.4508, 2.7018, 3.0929, 3.0245, 3.0318, 2.9292, 2.6527, 2.4884, 0.4236, 0.2500, 0.5000, 3.2047, 0.2500, 0.2500, 0.3850, 0.1924, 0.1446, 0.1202, 0.1000, 0.1000, 0.1093, 0.1374, 0.1867,
                 # [Part 4 extended] chroma hist8 (mirror lum scales) +
                 # logratio + curv moments + entropy/harmonic/polarity/phase
                 0.1924, 0.1446, 0.1202, 0.1000, 0.1000, 0.1093, 0.1374, 0.1867,
                 1.5000, 1.0000, 1.0000, 0.3000, 0.5000, 0.3000, 0.3000, 0.5000,
                 0.5000, 0.3000, 0.3000),
    "COLOUR": (10.5757, 31.4048, 10.8016, 31.7852, 11.0854, 32.0053, 11.3244, 32.2710, 11.3134, 32.2936, 11.0832, 32.1008, 10.7801, 31.7388, 10.5747, 31.4446, 9.9114, 29.8215, 10.4476, 31.1431, 11.2544, 32.3077, 11.7540, 32.5747, 11.7584, 32.4949, 11.2555, 32.3811, 10.4891, 31.2150, 9.9223, 29.8360, 9.1524, 27.8330, 10.0004, 30.1981, 11.3341, 32.4618, 11.9238, 32.3677, 11.9847, 32.4305, 11.3668, 32.6364, 10.0201, 30.1758, 9.1770, 27.8555, 0.7597, 0.6429, 0.1875, 19.8634, 10.6459, 31.2522, 13.6293, 3.5860, 10.5508,
                 # [Part 4 extended + 1D.5a] ΔL/100, Δchroma/100,
                 # chroma_share, edge-sided dAB/100 (placeholder)
                 0.0800, 0.0500, 0.2500, 0.0500),
    "SURFACE": (0.1594, 0.1616, 0.1662, 0.1674, 0.1675, 0.1659, 0.1628, 0.1585, 0.1554, 0.1591, 0.1635, 0.1586, 0.1612, 0.1618, 0.1582, 0.1551, 0.1492, 0.1573, 0.1639, 0.1628, 0.1619, 0.1623, 0.1568, 0.1480, 0.1529, 0.2191, 0.2500, 0.0973, 0.4754, 0.3674, 69.7800, 0.7782, 0.5497),
    # C4 ETH-80 FIT-only calibration; see docs/wiring.md.
    "STRUCTURE": (0.13844090283475205, 0.6984584516640034, 0.7086894911514621,
                  0.25, 0.2960763470099562, 0.2574040960566302, 0.23846152741417245,
                  # [Part 4 extended] tangent hist 3x4 + chroma contour 4+4
                  # + annulus valid frac + annulus energy
                  0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000,
                  0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000,
                  0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 3.0000),
}
```

### `matching/m70/contracts.py:232-234` — const `READOUT_TEMPERATURE`

```python
READOUT_TEMPERATURE: Dict[str, float] = {
    "BOUNDARY": 0.0771, "COLOUR": 0.1695, "SURFACE": 0.4415, "STRUCTURE": 0.3593578805181601,
}
```

### `matching/m70/frontend.py:75-85` — def `load_view`

```python
def load_view(path: str | Path, size: int | None = None) -> ViewInput:
    """Read graph evidence and dense measurements from the same RGB input.

    [Build P] `size` forwards to `load_fields` (see there); the
    image graph is built from the same (possibly resized) pixels,
    so graph anchors share the fields' frame."""
    fields = load_fields(path, size=size)
    graph = get_or_build(fields.image)
    if P.VIEWGRAPH_DROP_CLASSES:
        graph = without_classes(graph, P.VIEWGRAPH_DROP_CLASSES)
    return ViewInput(fields, graph)
```

### `perception/filters.py:205-205` — const `BT709_Y`

```python
BT709_Y = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
```

### `perception/filters.py:181-185` — const `M_srgb_to_xyz`

```python
M_srgb_to_xyz = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)
```

### `perception/filters.py:244-319` — def `compute_opponent_retinex`

```python
def compute_opponent_retinex(rgb_img: np.ndarray, extraction_scale: float = 5.0) -> dict:
    """Computes Retinex-normalized log-opponent (Weber-scaled) channels."""
    eps = 1e-4
    # [Audit] grayscale/RGBA safety: promote to (H, W, 3) first (the
    # tensordot below contracts axis 2), guard the empty frame before
    # any .max(), and align the float-range threshold with
    # opponent_channels (> 1.5 means a 0..255 float frame).
    arr = _promote_rgb3(np.asarray(rgb_img))
    if arr.size == 0:
        _z = np.zeros(arr.shape[:2], dtype=np.float64)
        return {"lum_comp": _z, "rg_comp": _z.copy(), "by_comp": _z.copy(),
                "sat_norm": _z.copy(), "hue": _z.copy()}
    if arr.dtype == np.uint8 or np.issubdtype(arr.dtype, np.integer) or float(arr.max()) > 1.5:
        rgb_float = arr.astype(np.float64) / 255.0
    else:
        rgb_float = arr.astype(np.float64)
    rgb_float = np.clip(rgb_float, 0.0, None)
    lin = srgb_to_linear(rgb_float)

    xyz = np.tensordot(lin, M_srgb_to_xyz, axes=([2], [1]))
    lms = np.tensordot(xyz, M_xyz_to_lms, axes=([2], [1]))

    log_L = np.log(np.maximum(lms[..., 0], 0.0) + eps)
    log_M = np.log(np.maximum(lms[..., 1], 0.0) + eps)
    log_S = np.log(np.maximum(lms[..., 2], 0.0) + eps)

    sigma_fine = max(1.0, extraction_scale * P.COLOR_RETINEX_SIGMA_FINE_RATIO)
    sigma_coarse = max(2.0, sigma_fine * P.COLOR_RETINEX_SIGMA_COARSE_RATIO)

    # [AUDIT #14 FIX] Floor illuminant scale at a fraction of the image short side
    s_ill = max(2.0, max(sigma_fine, P.COLOR_ILLUM_FRAC * min(arr.shape[:2])))
    illum_L = gaussian_filter(log_L, sigma=s_ill)
    illum_M = gaussian_filter(log_M, sigma=s_ill)
    illum_S = gaussian_filter(log_S, sigma=max(sigma_coarse, s_ill))

    r_L = log_L - illum_L
    r_M = log_M - illum_M
    r_S = log_S - illum_S

    sigma_smooth = max(1.0, 0.1 * sigma_fine)
    r_L = gaussian_filter(r_L, sigma=sigma_smooth)
    r_M = gaussian_filter(r_M, sigma=sigma_smooth)
    r_S = gaussian_filter(r_S, sigma=sigma_smooth)

    lum_raw = r_L + r_M
    rg_raw = r_L - r_M
    by_raw = r_S - (r_L + r_M) / 2.0

    alpha_LM = P.COLOR_LOG_OPPONENT_ALPHA_LM
    alpha_S = P.COLOR_LOG_OPPONENT_ALPHA_S

    lum_raw = np.clip(lum_raw, -2.5 * alpha_LM, 2.5 * alpha_LM)
    rg_raw = np.clip(rg_raw, -2.5 * alpha_LM, 2.5 * alpha_LM)

    by_weighted_raw = by_raw * P.COLOR_BY_WEIGHT
    by_weighted_raw = np.clip(by_weighted_raw, -2.5 * alpha_S, 2.5 * alpha_S)

    hue = np.arctan2(by_weighted_raw, rg_raw) % (2 * math.pi)
    sat_raw = np.sqrt(rg_raw**2 + by_weighted_raw**2)

    # [AUDIT #14 FIX] Below achromatic threshold, hue is noise -> clamp to 0.0
    hue = np.where(sat_raw < P.COLOR_ACHROMATIC_EPS, 0.0, hue)

    sat_norm = np.clip(sat_raw / P.COLOR_SAT_SCALE, 0.0, 1.0)

    lum_comp = np.tanh(lum_raw / alpha_LM)
    rg_comp = np.tanh(rg_raw / alpha_LM)
    by_comp = np.tanh(by_weighted_raw / alpha_S)

    return {
        "lum_comp": lum_comp,
        "rg_comp": rg_comp,
        "by_comp": by_comp,
        "sat_norm": sat_norm,
        "hue": hue,
    }
```

### `perception/filters.py:208-241` — def `linear_grey`

```python
def linear_grey(rgb: np.ndarray) -> np.ndarray:
    """sRGB (uint8, or float in [0, 1] / [0, 255]) -> BT.709 luminance on linear light.

    Used by opponent channels, keypoint detection and gradient geometry.
    A
    single-channel input is decoded as if R = G = B (a grey pixel), so the function is total.
    """
    a = np.asarray(rgb)
    if a.dtype == np.uint8 or np.issubdtype(a.dtype, np.integer):
        a = a.astype(np.float64) / 255.0
    else:
        a = a.astype(np.float64)
        if a.size and float(np.max(a)) > 1.5:
            a = a / 255.0
    a = np.clip(a, 0.0, 1.0)
    if a.ndim == 3:
        if a.shape[-1] >= 3:
            lin = srgb_to_linear(a[..., :3])
            y = (lin[..., 0] * BT709_Y[0] + lin[..., 1] * BT709_Y[1]
                 + lin[..., 2] * BT709_Y[2])
            #: [M39B / item 6c] ONE SWITCH, ONE OTHER GREY, AND IT IS NOT RUN UNTIL THE READ.
            #: `linear_grey` is the single definition every caller shares; `GREY_FORM` names the
            #: transfer applied to the luminance, and it defaults to "linear" -- the shipped
            #: reading.  "lstar" is the perceptual (CIE L*, on the 0..1 scale) reading, declared
            #: here so arm D of the read is one flag and not a second copy of this function.
            #: Nothing runs it before step 7: the pinned scores are measured under "linear".
            import parameters as _P
            if str(getattr(_P, "GREY_FORM", "linear")).lower() in ("lstar", "l*"):
                y = np.where(y > 216.0 / 24389.0,
                             116.0 * np.cbrt(y) - 16.0,
                             y * 24389.0 / 27.0) / 100.0
            return np.asarray(y, dtype=np.float32)
        a = a[..., 0]
    return srgb_to_linear(a).astype(np.float32)
```

### `perception/filters.py:193-195` — def `srgb_to_linear`

```python
def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """Gamma-decode sRGB to linear RGB."""
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
```

### caller `p6ext/runner.py:12-40` (references `build_channel_geometries`)

```python
from __future__ import annotations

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
from matching.m70.correspondence import NoCorrespondence, _unified_channel_sum, match_pair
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
```

### caller `p6ext/runner.py:161-189` (references `PLACE_MIN`)

```python
    for ch in CHANNELS:
        g = prev_geoms.get(ch)
        if g is None or g.view_id != pm.view_id:
            return False
        if tuple(g.place_ids) != tuple(pm.place_ids):
            return False
    return True


def fg_mask_from_box(shape, box):
    """[Build Z9 Part 3] bool fg mask from an (x0, y0, x1, y1) box
    (half-open, clipped to the frame): the prompted-enrollment
    box helper.  An empty/out-of-frame box yields an all-False
    mask, which gated builds abstain on honestly (FgMaskAbstain
    below PLACE_MIN) rather than cropping or upsampling."""
    m = np.zeros(shape[:2], dtype=bool)
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    h, w = m.shape
    x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
    y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
    if x1 > x0 and y1 > y0:
        m[y0:y1, x0:x1] = True
    return m


def build_tracked_map(prev_graph: Any, image: np.ndarray,
                      positions: Mapping[Any, Sequence[float]], *,
                      view_id: str, object_id: str,
                      descriptor_version: str = "v1",  # [Part 3] was "v2"
```

### caller `p6ext/runner.py:200-228` (references `build_place_map`)

```python
    On the insufficient-candidates `ValueError` from
    `build_place_map` (zero-Gabor population too small) returns
    ``(None, prev_geoms, False)`` — an honest abstention the caller
    must fall back from (e.g. a full `build_place_map`/`load_view`),
    never a fabricated map.
    """
    view_input = tracked_view_input(prev_graph, image, positions,
                                    live_ids=live_ids,
                                    support_radius=support_radius,
                                    ego_sim=ego_sim)
    try:
        #: [Part 3] fg_mask/gate_candidates_by_fg_mask were v2-only
        #: placemap params, deleted with v2; candidate isolation is
        #: now the tracked graph's job (tracked_view_input keep_ids).
        pm = build_place_map(
            "unused", view_id=view_id, object_id=object_id,
            descriptor_version=descriptor_version,
            view_input=view_input,
            region=region, support_radius=support_radius,
            coverage_fill=bool(coverage_fill),
            interior_map=interior_map)
    except ValueError:
        return None, (dict(prev_geoms) if prev_geoms else None), False
    if _geoms_reusable(prev_geoms, pm):
        return pm, dict(prev_geoms), True
    #: [Part 4] typed STRUCTURE / additive-first / local colour step
    #: are the sole path in continuity (opt-in params deleted).
    geoms = build_channel_geometries(pm, "unused",
                                     view_fields=view_input.fields)
```

### caller `scripts/inspect_channels.py:1-22` (references `build_place_map`)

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
import datetime
import json
```

### caller `scripts/inspect_channels.py:250-278` (references `build_channel_geometries`)

```python
                    "mask_pixels": int(_fr.mask_pixels),
                }
            else:
                cap["figure_region"] = None
            cap["edges"], cap["kind_counts"] = geom_edges(
                r.current_geoms, cap.get("idx_of", {}))
        caps[t] = cap
        print(f"[{tag}] capture t={t} fresh={cap['tracked_fresh']} "
              f"belief={cap['belief']['active']}", flush=True)
    return caps, view0, r


def full_build(image, tag, t, tmpdir, z5=False):
    from matching.m70 import frontend
    from matching.m70.continuity import build_channel_geometries
    from matching.m70.placemap import build_place_map
    pth = Path(tmpdir) / f"{tag}_full_{t}.png"
    Image.fromarray(image).save(pth)
    view = frontend.load_view(str(pth))
    pm = build_place_map(str(pth), view_id=f"{tag}:full{t}", object_id=tag,
                         descriptor_version="v1", view_input=view,  # [Part 3] was "v2"
                         coverage_fill=bool(z5))
    #: [Part 4] sole path (z5 flag kept only for CLI compatibility).
    geoms = build_channel_geometries(pm, str(pth), view_fields=view.fields)
    return view, pm, geoms


_Z5_FLAG = False  # set by main() (--enable-z5); legacy_tracked honours it

```

### caller `scripts/inspect_channels.py:589-617` (references `OBJECT_CORE_FRAC`)

```python
                   f"mean={st['mean']} std={st['std']} %0={st['pct_zero']} %mode={st['pct_mode']}")
            if hi <= lo:
                ttl += "\nCONSTANT"
        ax.set_title(ttl, fontsize=9, family="monospace")
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = Path(outdir) / f"lenses_{tag}_t{t:04d}.png"
    fig.savefig(p); plt.close(fig)
    return p


def panel_nodes(view, pm_full, cap, stats_out, tag, t, outdir):
    from matching.m70.placemap import OBJECT_CORE_FRAC, _sig_family
    img = cap["image"]
    field = view.fields.dense
    graph = view.graph
    sub = graph.subgraph
    anchors_map = dict(getattr(sub, "anchor_of_node", {}) or {})
    g_nodes = list(getattr(sub, "nodes", ()) or ())
    g_edges = list(getattr(sub, "edges", ()) or ())
    g_anch = np.array([anchors_map.get(u, anchors_map.get(str(u)))
                       for u in g_nodes if (u in anchors_map or str(u) in anchors_map)],
                      dtype=float).reshape(-1, 2) if g_nodes else np.zeros((0, 2))
    fam_counter = Counter()
    for u in g_nodes:
        s = graph.sigs.get(u) if hasattr(graph, "sigs") else None
        try:
```

### caller `scripts/pc_eval_video.py:41-69` (references `build_place_map`)

```python
import tempfile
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

### caller `scripts/pc_eval_video.py:375-403` (references `build_place_map`)

```python
    if abs(X[3]) < 1e-12:
        return None
    return X[:3] / X[3]


def _raw_place_maps(frames_sub, tag, tmp_root):
    """Full place maps for the enrollment subset (deterministic ids)."""
    d = Path(tmp_root) / f"{tag}_raw"
    d.mkdir(parents=True, exist_ok=True)
    pms, views = [], []
    for i, fr in enumerate(frames_sub):
        pth = d / f"raw{i}.png"
        Image.fromarray(fr).save(pth)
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
```

### caller `scripts/pc_eval_video.py:525-553` (references `build_channel_geometries`)

```python
    for pl in pm0.places:
        if pl.place_id in fused:
            z_o, s_o = fused[pl.place_id]
            z_m = a0 + b0 * z_o
            if np.isfinite(z_m) and z_m > 0.25 * a0:
                lifted_places.append(_dc_replace(
                    pl, view_id=stored_vid, z=float(z_m),
                    sigma_z=float(abs(b0) * s_o), observable_z=True))
                n_lifted += 1
                continue
        lifted_places.append(_dc_replace(pl, view_id=stored_vid))
    diag["n_lifted"] = n_lifted
    pm0_lifted = _dc_replace(pm0, view_id=stored_vid,
                             places=tuple(lifted_places))
    geoms0 = build_channel_geometries(pm0_lifted, str(
        Path(tmp_root) / f"{tag}_raw" / "raw0.png"),
        view_fields=view0.fields)
    stored = StoredObject(tag, (ViewGraph(pm0_lifted, geoms0),))
    return stored, view0, (float(a0), float(b0)), diag


def _conv_for_frame(conv0, C_t, X_scene, ring_dist):
    a_t = float(np.linalg.norm(np.asarray(C_t, float) - np.asarray(X_scene, float))) \
        if X_scene is not None else float(ring_dist)
    return a_t, float(conv0[1] * a_t / conv0[0])


def _synth_map_b(pm_prev, pos_prev, pos_next, match_tol=3.0,
                 view_id="synth_next"):
```

### caller `scripts/pc_eval_w_trackA_bonn.py:17-45` (references `build_place_map`)

```python
"""
from __future__ import annotations

import argparse, json, math, sys, tempfile, time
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
```

### caller `scripts/pc_eval_w_trackA_bonn.py:174-202` (references `build_place_map`)

```python
        dts=_nearest(ts,dep); dimg=np.asarray(Image.open(seq/dts[1]))
        mx,my=_depth_maps(W0,H0)
        dep_u=cv2.remap(dimg,mx,my,cv2.INTER_NEAREST,borderValue=0)
        dep_s=cv2.resize(dep_u,(int(width),h),interpolation=cv2.INTER_NEAREST) \
            if (int(width),h)!=(W0,H0) else dep_u
        depth_m.append(dep_s.astype(np.float32)/5000.0)
    K=np.array([[FX*sx,0,CX*sx],[0,FY*sx,CY*sx],[0,0,1]],float)
    return frames,recs,depth_m,K,first_wh

PNG_CACHE=Path(tempfile.mkdtemp(prefix="bonn_trackA_png"))
def build_pm(fr,i,tag):
    p=PNG_CACHE/f"{tag}_{i}.png"
    if not p.exists(): Image.fromarray(fr.astype(np.uint8)).save(p)
    view=frontend.load_view(str(p))
    pm=build_place_map(str(p),view_id=f"{tag}:{i}",object_id=tag,
                       descriptor_version="v1",view_input=view)  # [Part 3] was "v2"
    return pm,view

def dlt_depth(P_a,P_b,x_a,x_b):
    """Two-view DLT triangulation. [Build Y] returns BOTH cameras'
    residuals and depths in a dict {X, ra, rb, rmax, za, zb} (was:
    one-sided -- resid vs x_a only, ignoring P_b -- so a point
    consistent in A but garbage in B, z<0 or z>1000m, passed with
    resid~0 and poisoned every downstream statistic)."""
    def row(P,x,y): return np.stack([y*P[2]-P[1], P[0]-x*P[2]])
    A=np.vstack([row(P_a,x_a[0],x_a[1]),row(P_b,x_b[0],x_b[1])])
    _,_,Vt=np.linalg.svd(A)
    X=Vt[-1]
    if abs(X[3])<1e-12: return None
```

### caller `scripts/pc_eval_w_trackA_bonn.py:422-450` (references `build_channel_geometries`)

```python
            b0,a0=float(coef[0]),float(coef[1]); fit_n=int(m.sum())
    print(f"Enrollment (frames 0,20,40,60 = stride 1,2,3): n_places0={len(pm0.places)} n_fused={len(fused)} n_lifted={sum(1 for pl in pm0.places if pl.place_id in fused)} n_obs={n_obs}",flush=True)
    print(f"  DLT scale fit: a0={a0:.6f} b0={b0:.6f} fit_n={fit_n}  (no fallback; report honestly)",flush=True)
    # Build stored object with lifted depths
    lifted=[];n_lifted=0
    for pl in pm0.places:
        if pl.place_id in fused:
            zo=float(fused[pl.place_id][0][2]); zm=a0+b0*zo
            if np.isfinite(zm) and zm>0.25*a0:
                lifted.append(_dc(pl,view_id=f"{tag}:stored",z=float(zm),
                                  sigma_z=float(abs(b0)*np.sqrt(max(float(fused[pl.place_id][1][2][2]),0.0))),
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
```

### caller `scripts/pc_eval_w_trackB_animals.py:13-41` (references `build_place_map`)

```python
import argparse, glob, json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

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
from pc_eval_video import (LKTracks, split_bg_fg, _border_textured,
                           _track_gray, harness_profile)


def load_frames_gray(seq_dir, max_frames=0, stride=1):
    files = sorted(glob.glob(str(seq_dir / "*.*")))
```

### caller `scripts/pc_eval_w_trackB_animals.py:58-86` (references `coverage`)

```python
        return None
    gf = gt_files[min(idx, len(gt_files) - 1)]
    im = Image.open(gf).convert("L")
    im = im.resize((size[0], size[1]), Image.NEAREST)
    arr = np.asarray(im, np.uint8)
    return arr > 0


def harness_profile():
    def curve(ch):
        return CAL.LLRCurve(channel=ch, relation="agreement",
                            edges=(0.0, 0.5, 1.0), llr=(-0.5, 1.5),
                            support=(10, 10), chance=0.0)
    return CAL.CalibratedLLRProfile(
        coverage=CAL.LLRCurve.neutral(CAL.COVERAGE_CHANNEL,
                                      CAL.COVERAGE_RELATION),
        dustbin=CAL.LLRCurve.neutral(CAL.DUSTBIN_CHANNEL,
                                     CAL.DUSTBIN_RELATION),
        channels={ch: curve(ch) for ch in ("BOUNDARY", "COLOUR",
                                           "SURFACE", "STRUCTURE")},
        combo_weights={"BOUNDARY": 1.0, "COLOUR": 1.0,
                       "SURFACE": 1.0, "STRUCTURE": 1.0})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-dir", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--max-frames", type=int, default=0)
```

### caller `scripts/pc_eval_w_trackB_animals.py:93-121` (references `build_place_map`)

```python
    a = ap.parse_args()

    imgs, files = load_frames_gray(Path(a.seq_dir),
                                   max_frames=a.max_frames, stride=a.stride)
    n = len(imgs)
    size = (imgs[0].shape[1], imgs[0].shape[0])
    tag = Path(a.seq_dir).name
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
```

### caller `scripts/ruler_rigorous.py:6-34` (references `build_place_map`)

```python
place-maps to disk for fast re-runs.
"""
from __future__ import annotations

import json, math, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, "E:/Percept6/percept6_buildw")
from matching.m70 import frontend
from matching.m70.placemap import build_place_map
from matching.m70.correspondence import match_pair as _match_pair
from matching.m70 import dorsal as _DOR
from matching.m70 import bundle3d as _B3D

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

### caller `scripts/ruler_rigorous.py:116-144` (references `build_place_map`)

```python
        dep_u=cv2.remap(dimg,mx,my,cv2.INTER_NEAREST,borderValue=0)
        dep_s=cv2.resize(dep_u,(128,h),interpolation=cv2.INTER_NEAREST) \
            if (128,h)!=(W0,H0) else dep_u
        depth_m.append(dep_s.astype(np.float32)/5000.0)
    return frames,recs,depth_m,first_wh

def build_pm_cache(frames,cache_dir,tag):
    cache_dir=Path(cache_dir); cache_dir.mkdir(parents=True,exist_ok=True)
    out={}
    for i,fr in enumerate(frames):
        p=cache_dir/f"{tag}_{i}.png"
        if not p.exists(): Image.fromarray(fr.astype(np.uint8)).save(p)
        if p.exists():
            view=frontend.load_view(str(p))
            pm=build_place_map(str(p),view_id=f"{tag}:{i}",object_id=tag,
                               descriptor_version="v1",view_input=view)  # [Part 3] was "v2"
            out[i]=(pm,view)
    return out

def main():
    stride=20
    frames,recs,depth_m,first_wh=load_bonn(stride)
    n=len(frames)
    print(f"{n} strided frames stride={stride} {first_wh}",flush=True)
    cache=Path(tempfile.mkdtemp(prefix="bonn_ruler_cache"))
    pms=build_pm_cache(frames,cache,"ruler")
    print(f"built {len(pms)} place-maps in {cache}",flush=True)
    R_list=[r.R_wc for r in recs]; C_list=[r.C for r in recs]
    all_z=[];all_g=[];pair_info=[];n_total=0;n_lifted=0;n_pairs=0
```

### caller `scripts/runner_only.py:1-29` (references `build_place_map`)

```python
"""Track A runner-only on strided Bonn (no depth block): ego/stage2/stage3/evidence."""
from __future__ import annotations

import argparse, json, sys, tempfile, time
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
```

### caller `scripts/runner_only.py:106-134` (references `build_place_map`)

```python
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--stride",type=int,default=20)
    ap.add_argument("--max-frames",type=int,default=0)
    ap.add_argument("--out",required=True)
    a=ap.parse_args()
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
```

### caller `scripts/trackb_check.py:8-36` (references `build_place_map`)

```python
"""
from __future__ import annotations

import argparse, glob, json, sys, tempfile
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

```

### caller `scripts/trackb_check.py:37-65` (references `build_place_map`)

```python
def load_gt_mask(gt_dir,idx,files,size):
    gt_files=sorted(glob.glob(str(gt_dir/"*.*")))
    if not gt_files: return None
    gf=gt_files[min(idx,len(gt_files)-1)]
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
```

### caller `scripts/trackb_unmasked.py:8-36` (references `build_place_map`)

```python
"""
from __future__ import annotations

import argparse, glob, json, sys, tempfile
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

```

### caller `scripts/trackb_unmasked.py:37-65` (references `build_place_map`)

```python
def load_gt_mask(gt_dir,idx,files,size):
    gt_files=sorted(glob.glob(str(gt_dir/"*.*")))
    if not gt_files: return None
    gf=gt_files[min(idx,len(gt_files)-1)]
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
```

### caller `matching/atoms/v3_basis.py:1-18` (references `_view_precompute`)

```python
"""Percept6 Learned Atoms - patch basis (spec v11.0; BASIS_VERSION below).

Six atom forms over the per-view v2 precompute (placemap
``_view_precompute``, which also exposes smoothed opponent planes).
Every block returns
``(vec, valid, valid_dims, dir_valid, coherence)`` plus
``basis_version="v7"`` (see :class:`V3Block`); LAYOUT blocks add
``polarity_valid`` / ``axial_valid`` / ``contrast``.

Forms (dims / min_dims frozen for Part 1):
  BOUNDARY-full      18 / 9   Di Zenzo tensor, 2 rings x 8 axial
                              soft bins relative to the pooled inner-disk
                              orientation + mean magnitude + [1D.5]
                              chroma log energy share.  Validity: mean
                              tensor trace over the valid disk
                              >= TRACE_FLOOR (total Di Zenzo trace,
                              so isoluminant chroma edges - zero
                              luminance gradient, nonzero opponent
```

### caller `matching/atoms/v3_basis.py:77-105` (references `coverage`)

```python
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter as _gf

BASIS_VERSION = "v7"  # [S2.2-3] COLOUR vec[7] raw dL* -> log-luminance contrast (was v6: [1D.5] SURFACE band ratios; LAYOUT 4-group + logcontrast/polarity; BOUNDARY chroma share; COLOUR centre-surround dims)
RADII_DIVISORS: Tuple[int, ...] = (32, 22, 16)

#: Frozen Part-1 floors (spec starred values; dev-tunable later).
TRACE_FLOOR = 1e-3          # mean Di Zenzo trace (log-grad^2 units)
#: pair-level: both sides below this mean chroma (Lab units) abstain
COLOUR_CHROMA_FLOOR = 0.5
#: cube-root luminance denominator floor for COLOUR (L* ~ 25)
COLOUR_DENOM_FLOOR = 0.35
#: per-ring/disk valid-pixel coverage floor for dim validity
COVERAGE_RING_MIN = 0.5
DIR_COHERENCE_MIN = 0.30    # pooled inner-disk tensor coherence for dir_valid
POLARITY_FLOOR = 0.20       # |half_diff| / c_pol
CONTRAST_FLOOR = 0.05       # c_pol / c_ax floor (log-lum std units)

FORM_DIMS: Dict[str, int] = {
    "BOUNDARY-full": 18, "BOUNDARY-collapsed": 2, "COLOUR": 8,
    "SURFACE": 12, "LAYOUT-pol": 35, "LAYOUT-ax": 18,
}
MIN_DIMS: Dict[str, int] = {
    #: [1A.3] BOUNDARY-collapsed 2->1 and LAYOUT-ax 5->1: both are
    #: designed fallbacks whose whole point is scoring on a REDUCED
    #: dim set (one surviving ring under partial occlusion; the
    #: rotation-invariant centre-outer dim alone when the alignment
```

### caller `matching/atoms/v3_basis.py:319-347` (references `coverage`)

```python
    _jxx, _jyy, _jxy, trace, coh = _tensor(
        {k: patch.plane(k).astype(np.float64)
         for k in ("gx_lg", "gy_lg", "gx_o1", "gy_o1", "gx_o2", "gy_o2")})
    co_c, dir_valid = _dir_valid(patch)
    disk_v = patch.disk & valid_grad
    mean_trace = float(trace[disk_v].mean()) if disk_v.any() else 0.0
    valid = bool(disk_v.any() and mean_trace >= TRACE_FLOOR)
    rel = (ang0 - patch.ang0_center) % math.pi
    vec = np.zeros(18, dtype=np.float64)
    full_mask = [False] * 18
    collapsed = np.zeros(2, dtype=np.float64)
    coll_mask = [False, False]
    for ring_i, ring_mask in enumerate((patch.inner, patch.outer)):
        rm = ring_mask & valid_grad
        # [Part 2B4/4.1d] ring coverage floor: a ring measured on a
        # small valid fragment does not normalize into a histogram.
        _ring_cov = float(rm.sum()) / max(1, int(ring_mask.sum())) \
            if ring_mask.any() else 0.0
        #: [1A.3] the collapsed (per-ring mean magnitude) form must
        #: stay usable on a partially occluded ring -- a mean over
        #: the surviving fragment is exactly its robustness point.
        #: Only the normalized full histogram is coverage-gated.
        if rm.any():
            collapsed[ring_i] = float(mag[rm].mean())
            coll_mask[ring_i] = True
        if _ring_cov < COVERAGE_RING_MIN:
            continue
        if rm.any() and float(mag[rm].sum()) > 1e-12:
            pos = (rel[rm] / math.pi * 8.0) % 8.0
```

### caller `matching/m70/correspondence.py:14-42` (references `_in_region`)

```python
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import contracts as CT
from matching.m70 import calibration as CAL
from matching.m70 import variable_similarity as VS
from matching.m70 import query_weighting as QW
from matching.m70.placemap import _in_region
from matching.m70.continuity import (KIND_FAMILY, _normed, _wrap,
                                     _wrap_signed_pi, W_MIN,
                                     dim_agreement, geometry_only_weight,
                                     kind_affinity)
from matching.m70.contracts import (CHANNELS, KERNEL_MODE, KERNEL_MODES,
                                    READOUT_TEMPERATURE,
                                    ChannelGeometry, GeometryEdge, PlaceMap,
                                    SharedAlignment)

TWO_PI = 2.0 * math.pi

#: pose-family voting.
ROT_BIN: float = TWO_PI / 24.0                 # 15 degrees
TRANS_BIN_FRAC: float = 0.5                    # of the map's support radius
```

### caller `matching/m70/correspondence.py:53-81` (references `coverage`)

```python
REL_TRIM_FRAC: float = 0.10
#: refinement.
GATE_FRAC: float = 1.5                         # x support radius (axis-scaled)
REFINE_ROUNDS: int = 2
TOPO_LAMBDA: float = 0.35                      # continuity weight in rescoring
#: [audit 1A] smooth missing-endpoint handling: a channel's effective
#: topology weight grows with its number of COMPARABLE typed edges
#: (edges whose target endpoint is matched), so a channel with no usable
#: edge evidence falls back to the node readout instead of being dragged
#: to zero by unmatched endpoints.
EDGE_SMOOTH: float = 10.0
COARSE_KEEP: int = 600
#: cross-family bridge proposals per place (sparse, but not landmark-locked).
BRIDGE_SAMPLE: int = 50
#: [AUDIT 4] typed-geometry comparison + coverage + refine costs.
BEARING_TOL: float = math.radians(25.0)        # [Part 2C-GEO] angular slack (Gaussian sigma): was pi/3 (60deg) -- an aligned bearing could still score ~1 and an off-by-45deg bearing ~0.57, far too weak to veto wrong assignments.  25deg keeps aligned bearings ~1 while 45deg off scores ~0.04.
RATIO_TOL: float = math.log(1.5)               # multiplicative ratio slack
FEAT_LAMBDA: float = 0.5                       # place-feature credit in refine
TOPO_COST_LAMBDA: float = 0.3                  # typed-topology credit in refine
#: [Build F3 / #6] ALLOWLIST for `_extra_agreement`: only typed,
#: comparable EDGE-STRUCTURE cues.  Derived/accidental extras are NEVER
#: compared: `figure_weight` (view-level weighting, not edge geometry),
#: `photo_continuity` / `geom_continuity` (already the compared signals
#: themselves -- comparing them again double-counts), `long_range`
#: (graph-construction provenance), and the zeroed v2 BOUNDARY flags
#: (`t_junction` / `vertex_junction` / `termination` / `border_own` when
#: both sides are 0 -- absence of a junction is not agreement evidence).
EXTRA_AGREEMENT_KEYS = frozenset({
    "turn_rad", "gap_n", "chord_align", "curv_agree", "bend_sign",
```

### caller `matching/m70/correspondence.py:143-171` (references `_in_region`)

```python
    ``region_a``/``region_b`` (fovea disks) restrict EACH side's anchors
    to its own ROI before the percentiles so out-of-region distractors
    cannot move the global scale [Build S: per-side regions -- map A's
    ROI must never scope map B].  Legacy ``region`` applies to both
    sides when a per-side region is not given.
    """
    if region_a is None:
        region_a = region
    if region_b is None:
        region_b = region

    def wh(pm: PlaceMap, reg: Optional[Sequence[float]]) -> Tuple[float, float]:
        xy = np.asarray([p.anchor for p in pm.places], dtype=np.float64)
        if reg is not None:
            keep = _in_region(xy, reg)
            if keep.any():
                xy = xy[keep]
        lo = np.percentile(xy, 5, axis=0)
        hi = np.percentile(xy, 95, axis=0)
        d = np.maximum(hi - lo, 1.0)
        return float(d[0]), float(d[1])
    wa, ha = wh(pm_a, region_a)
    wb, hb = wh(pm_b, region_b)
    return max(wb / wa, 1e-3), max(hb / ha, 1e-3)


def _warp(pts: np.ndarray, A: np.ndarray, t: np.ndarray,
          ca: np.ndarray) -> np.ndarray:
    """x_b ~= A (x_a - ca) + t   (A: 2x2 affine, ca: A's centroid)."""
```

### caller `matching/m70/recognition.py:1-23` (references `build_channel_geometries`)

```python
"""Public single-view path into the graded structural matcher."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from matching.m70 import contracts as CT
from matching.m70 import frontend
from matching.m70.continuity import build_channel_geometries
from matching.m70.contracts import COLOUR_CONSTANCY_MODES, ChannelGeometry, PlaceMap
from matching.m70.correspondence import match_pair
from matching.m70.placemap import build_place_map


@dataclass(frozen=True)
class ViewConfig:
    """Settings for a view representation, not score or benchmark switches."""

    #: [Build F2] None resolves per descriptor version: v1 -> "none",
    #: v2 -> clutter-gated "border_illuminant".
    colour_constancy: Literal["none", "grey_world", "retinex",
                              "border_illuminant"] | None = None
    #: [Build B3] M70 active graph is hybrid local + sparse typed long-range.
```

### caller `matching/m70/recognition.py:41-69` (references `build_place_map`)

```python
        if self.edge_graph_mode not in ("all_pairs", "knn", "hybrid"):
            raise ValueError(f"unknown edge_graph_mode {self.edge_graph_mode!r}")


@dataclass(frozen=True)
class ViewGraph:
    places: PlaceMap
    channels: dict[str, ChannelGeometry]


def build_view(path: str, *, view_id: str, object_id: str,
               config: ViewConfig = ViewConfig()) -> ViewGraph:
    """Build shared Places and their four separate channel geometries."""
    view = frontend.load_view(path)
    places = build_place_map(path, view_id=view_id, object_id=object_id,
                             colour_constancy=config.colour_constancy,
                             surface_lum_only=config.surface_lum_only,
                             descriptor_version=config.descriptor_version,
                             view_input=view)
    channels = build_channel_geometries(places, path,
                                        edge_graph_mode=config.edge_graph_mode,
                                        view_fields=view.fields)
    return ViewGraph(places, channels)


def match_views(query: ViewGraph, candidate: ViewGraph, *, vsim=None,
                motif_model=None, motif_weight: float = 0.25,
                query_weighting: bool = False,
                query_self=None,
```

### caller `matching/m70/retrieval.py:21-49` (references `_in_region`)

```python
import numpy as np

from matching.m70 import contracts as CT
from matching.m70.contracts import (CHANNELS, KERNEL_MODE, KERNEL_MODES,
                                    READOUT_DIMS, READOUT_SCALES,
                                    READOUT_TEMPERATURE, PlaceMap)

def _version_from_width(width: int) -> str:
    """Recover descriptor version from the concatenated feature width."""
    for ver in CT.DESCRIPTOR_VERSIONS:
        dims = CT.readout_dims_for(ver)
        if sum(dims[ch] for ch in FEATURE_CHANNELS) == int(width):
            return ver
    raise ValueError("unknown feature width %r" % (width,))
from matching.m70.placemap import _in_region

__all__ = ["global_summary", "divisive_normalize", "pre_gate", "soft_pool",
           "place_features", "chamfer_distance", "coarse_gate",
           "PRE_GATE_TOP_M", "POOL_TAU", "PRE_GATE_KQ",
           "STAGE1_CUTOFF", "STAGE1_KEEP"]

#: [Item 5 gate] top-M survivors of the coarse pre-gate (plan: top-3 on
#: 100% of FIT cohorts).
PRE_GATE_TOP_M: int = 3
#: [audit 2C / Finding T, RESOLVED on fit32 2026-12-18] the chamfer stage
#: scores ALL FOUR channels (V1: BOUNDARY + COLOUR + SURFACE + STRUCTURE,
#: each temp/dim balanced in :func:`place_features`).  Finding T said
#: STRUCTURE (r_norm, theta -- object-centered layout) cannot live in a
#: channel set that CLAIMS layout independence; the honest resolution is to
```

### caller `matching/m70/retrieval.py:101-129` (references `_in_region`)

```python
    6. texture hists: roughness (6 bins over [0, 50] -- the clip range of
       the std/mean activity ratio, audit 2D: the old (0, 3) range stuffed
       every value >= 3 into one bin) + activity (6 bins over [0, 3]).

    fam+shape blocks measurably hurt in the v2 ladder (13/32) and are gone.
    Each block is L2-normalized before concatenation so the readout
    blocks cannot drown the histograms; ranking then uses per-dim cohort
    z-scored cosine (pre_gate), which validated well above raw cosine.
    """
    places, readouts = list(pm.places), list(pm.readouts)
    version = CT.descriptor_version_of_readouts(readouts)
    if region is not None:
        #: [v2 / section 7 fovea] the descriptor reads ONLY Places inside
        #: the ROI; out-of-region anchors cannot shift the summary.
        keep = _in_region(np.asarray([p.anchor for p in places],
                                     dtype=np.float64), region)
        if not keep.any():
            raise ValueError("region contains no Places for %r"
                             % (pm.view_id,))
        places = [p for p, k in zip(places, keep) if k]
        readouts = [r for r, k in zip(readouts, keep) if k]
    mats = {ch: np.asarray([getattr(r, ch.lower()) for r in readouts],
                           dtype=np.float64) for ch in CHANNELS}
    #: [Build A2] soft figure_weight enters downstream scoring: Places that
    #: are mostly backdrop contribute less to the coarse descriptor; default
    #: 1.0 (uniform masks / cluttered-border abstention) leaves it unchanged.
    w_fig = np.asarray([float(getattr(p, "figure_weight", 1.0))
                        for p in places], dtype=np.float64)
    w_fig = np.clip(w_fig, 0.0, 1.0)
```

### caller `matching/m70/retrieval.py:304-332` (references `_in_region`)

```python
    ``mean_d exp(-dz_d^2 / T_ch)`` per channel (so one outlier dim cannot
    dominate the distance either); ``legacy`` keeps the L2 chamfer.

    [Finding T / V1] ``FEATURE_CHANNELS`` = all four channels (see the
    constant's ledger): STRUCTURE's object-centered polar descriptors are
    included, so this vector is NOT claimed to be layout-independent --
    the honest claim is narrower (bag of local readout vectors).
    """
    if kernel_mode not in KERNEL_MODES:
        raise ValueError("unknown kernel_mode %r" % (kernel_mode,))
    readouts = list(pm.readouts)
    version = CT.descriptor_version_of_readouts(readouts)
    if region is not None:
        #: [v2 fovea] restrict the query Places to the ROI.
        keep = _in_region(np.asarray([p.anchor for p in pm.places],
                                     dtype=np.float64), region)
        if not keep.any():
            raise ValueError("region contains no Places for %r"
                             % (pm.view_id,))
        readouts = [r for r, k in zip(readouts, keep) if k]
    scales = CT.readout_scales_for(version)
    temps = CT.readout_temperature_for(version)
    blocks = []
    for ch in FEATURE_CHANNELS:
        w_ch = 1.0
        if bag_channel_weights is not None:
            w_ch = float(bag_channel_weights.get(ch, 1.0))
            if w_ch <= 0.0:
                continue
```

### caller `p6ext/consensus.py:1-21` (references `coverage`)

```python
"""[Build Z7a→Z7b] Dense typed cross-channel boundary layer ``B(x,y)``.

A pure, read-only layer *above* extraction: it consumes dense
per-pixel measurements and types every strong physical discontinuity
by the independent physical cause(s) that produced it.  It never
feeds back into extraction (zero circular poisoning) and it never
biases the 150-place coverage sample, which deliberately protects
low-texture interiors for STRUCTURE annulus sectors.

Measurement reuse (verified in code): Z7a used raw ``sigma=1.0`` Lab
gradients and typified ``colour_only`` at only 0.7–1.7% of pixels.
Build Z7b instead wires the front end's own multi-scale
centre-surround contrast maps from ``perception.local_difference``
— ``activity_col_2/4`` (signed opponent-plane DoG ratios: isoluminant
sign flips fire, luminance-only blanket stripes stay dark) and
``activity_lum_2/4`` (pooled Gabor-energy DoG ratios) — replicating
their exact formulas (same planes via ``planes_from_rgb``, same
pool/centre/surround fractions, same local-Weber denominators; the
colour replica is bit-comparable to the enrollment maps, max diff
~2e-7 = float32 rounding).  The Gabor bank is built once per frame
scale and cached; responses cost ~0.15 s on a 128×228 frame, and the
```

### caller `p6ext/consensus.py:68-96` (references `_rgb_to_lab`)

```python

Honest abstention: the motion cue is ``None`` when no flow is given;
the colour cue is ``None`` for single-channel (greyscale) input.
Invalid inputs raise typed ``TypeError``/``ValueError`` — no bare
``except`` anywhere in this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter

from matching.m70.placemap import _rgb_to_lab
from perception.chain_flanks import planes_from_rgb
from perception.filters import GaborBank, compute_responses, opponent_channels
from perception.local_difference import (CENTRE_FRAC, DENOM_FLOOR_FRAC,
                                         POOL_FRAC, SURROUND_FRAC,
                                         bank_sigma)

CAUSE_NONE = 0
CAUSE_LUMINANCE_ONLY = 1
CAUSE_COLOUR_ONLY = 2
CAUSE_TEXTURE_ONLY = 3
CAUSE_MOTION_ONLY = 4
CAUSE_MULTI = 5

CAUSE_NAMES: Dict[int, str] = {
```

### caller `p6ext/consensus.py:547-575` (references `_sample`)

```python
                             mode="nearest")
    else:
        rg = np.zeros_like(L)
        by = np.zeros_like(L)
    # edge normal = uphill direction of log-luminance (toward light side)
    logL = np.log(np.maximum(gaussian_filter(lum_src, 1.5, mode="nearest"),
                             1e-4))
    gy, gx = np.gradient(logL)
    gn = np.hypot(gx, gy)
    gs = np.where(gn > 1e-9, gn, 1.0)
    nx, ny = gx / gs, gy / gs
    tx, ty = -ny, nx
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    def _sample(F, ox, oy):
        return map_coordinates(F, [yy + oy, xx + ox], order=1,
                               mode="nearest")

    eps_l = 1e-3
    # --- Part 1: normalised-chromaticity agreement across the edge
    LA = np.maximum(_sample(L, d * nx, d * ny), eps_l)
    LB = np.maximum(_sample(L, -d * nx, -d * ny), eps_l)
    uAx = _sample(rg, d * nx, d * ny) / LA
    uAy = _sample(by, d * nx, d * ny) / LA
    uBx = _sample(rg, -d * nx, -d * ny) / LB
    uBy = _sample(by, -d * nx, -d * ny) / LB
    mA = np.hypot(uAx, uAy)
    mB = np.hypot(uBx, uBy)
    eps_c = 0.03
```

### caller `p6ext/figure.py:74-102` (references `coverage`)

```python
  & von der Heydt 2000) with contour-completion-side support in the
  spirit of the association field (Field, Hayes & Hess 1993); the
  hole-filling/closing here is engineering pooling, NOT literal
  isomorphic BCS/FCS filling-in.  Raw maps (B, COLOUR, SURFACE,
  STRUCTURE, the 150-place sample) are never modified.
* **Stripe suppression lives here:** an interior reflectance stripe
  (fur band, brightness stripe *inside* the figure's outline) fails
  the consistency gates and becomes a hole — hole-filling then
  marks it interior to F, while the same pixels remain fully typed
  in B.  (A shadow band that cuts the object edge-to-edge can still
  split growth; F is an apparent-surface region, and the split is
  the honest output for that evidence.)

Pure function of its inputs; typed errors only.  The 150-place
coverage sample is untouched (F reads places, never writes them) —
``place_capture_rate`` only *reports* how many sampled places fall
inside the figure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple
import warnings

import numpy as np
from scipy.ndimage import (binary_closing, binary_dilation,
                           binary_erosion, binary_fill_holes,
                           distance_transform_edt, gaussian_filter, label,
                           sobel, uniform_filter)
```

### caller `p6ext/figure.py:824-852` (references `_rgb_to_lab`)

```python
            0.0)
    if depth_order is not None and "parallax" in wmap:
        lo = lo + np.where(
            gro > 0.05,
            float(wmap["parallax"])
            * np.clip(np.asarray(depth_order, np.float64), -1.0, 1.0),
            0.0)
    lo = np.clip(lo, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-lo))).astype(np.float32)


def _lab_of(image) -> Optional[np.ndarray]:
    """HxWx3 float Lab for an RGB/grey frame, mirroring
    :func:`build_figure`'s input handling exactly (grey enters as
    R=G=B through the same ``_rgb_to_lab`` normalisation).  None
    for any other shape."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        _g3 = np.stack([arr, arr, arr], axis=-1)
        lab_l = np.asarray(_rgb_to_lab(_g3)[0], float)
        return np.stack([lab_l, np.zeros_like(lab_l),
                         np.zeros_like(lab_l)], axis=-1)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return np.stack([np.asarray(c, float)
                         for c in _rgb_to_lab(arr)], axis=-1)
    return None


def _norm01_lum(a) -> Optional[np.ndarray]:
```

### caller `p6ext/figure.py:892-920` (references `_rgb_to_lab`)

```python
    ``enclosure``: optional precomputed [0,1] dense enclosure map
    (see :func:`_enclosure_map`); when given it is used verbatim
    (after validation) instead of recomputing -- the runner passes
    the map it already diffused this frame [Build Z7h].  None
    computes it internally.
    """
    cfg = cfg or FigureConfig()
    if layers is None:
        raise TypeError("layers is None")
    arr = np.asarray(image)
    is_colour = False
    if arr.ndim == 2:
        shape = arr.shape
        # [Build Z7f audit fix] greyscale enters in CIE L* [0,100]
        # through the SAME _rgb_to_lab normalisation as colour
        # frames (grey read as R=G=B): uint8 [0,255] and float
        # [0,1] inputs now agree, and a max=1 uint8 frame reads
        # near-black (L* < 1) instead of L=1.0 on a 0-255 scale
        # that silently loosened every L* gate by 2.55x.
        _grey3 = np.stack([arr, arr, arr], axis=-1)
        lab_l = np.asarray(_rgb_to_lab(_grey3)[0], float)
        lab_a = np.zeros(shape)
        lab_b = np.zeros(shape)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        is_colour = True
        shape = arr.shape[:2]
        # raw input (uint8 preserved where given): _rgb01 inside
        # _rgb_to_lab owns the single scale normalisation.
        lab_l, lab_a, lab_b = (np.asarray(c, float)
```

### caller `p6ext/tracking_view.py:56-84` (references `build_place_map`)

```python
        node_positions=restrict(graph.node_positions, nodes))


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
```

### caller `p6ext/tracking_view.py:99-127` (references `PLACE_MIN`)

```python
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

```

### caller `p6ext/tracking_view.py:276-304` (references `PLACE_MIN`)

```python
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
```
