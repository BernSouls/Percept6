### `contours_ownership/chain_formation.py:2666-2738` — def `form_chains`

```python
def form_chains(
    peaks: List[Dict],
    endstopped_map,
    median_wavelength: float,
    chain_max_gap_factor: float = 2.0,
    chain_angle_tol: float = 0.3,  # [M2] superseded by co-circularity
    chain_endstop_max: float = CHAIN_ENDSTOP_MAX,
    chain_min_peaks: int = 2,
    orientations: Optional[np.ndarray] = None,
    integration: Optional[np.ndarray] = None,
    sfs: Optional[np.ndarray] = None,
    link_support_min: float = LINK_SUPPORT_MIN,
) -> List[Tuple[List[int], bool]]:
    """Group peaks into chains. Returns (chain, is_ring) tuples, each chain
    being a list of indices into ``peaks`` ordered along the chain. Chains
    smaller than ``chain_min_peaks`` are dropped. Uses only peak["x"],
    peak["y"], peak["theta"] (or ``orientations`` when supplied, which is
    the same length and index-aligned with ``peaks``).

    ``integration``/``sfs`` are the field's integration array and spatial
    frequencies. When supplied, the link-support rule (LINK_SUPPORT_MIN) is
    applied; when omitted, only the geometric, corner and end-stop rules
    gate adjacency, which is the behaviour callers that have no field (unit
    tests, synthetic peak lists) rely on.

    ``endstopped_map`` is the R-D3 v2 evidence bundle:
    ``(rel_best, side[, thetas])`` from
    ``lenses.derived_common.endstopped_map_for(observation)`` —
    the RAW pre-normalization energy plane and the map's open-side sign,
    or a plain 4-D raw-energy array (side=None — the chord gate then never
    rejects), or None (no evidence, nothing rejects). The chord gate
    follows the R-D3 v2 amendment: matched-orientation evidence floored
    against the channel's med + 3*MAD_raw with an eps_q backstop; only
    samples within one chain spacing of an endpoint count; mid-chord
    claims are ignored; a claim rejects only with its open side facing
    along the chord toward the other endpoint; subtractive over rejections
    only.

    This is the ORDINARY path: no occlusion bridging. Junction separation
    is the SAME structural split `form_chains_detailed` uses (U4/CH-1):
    `_apply_junction_split` runs on the spanning tree before path
    decomposition, so a stem terminating on a through-contour is released as
    its own component rather than stitched into it. Nothing here bridges an
    occluded gap."""
    g = _graph_components(
        peaks,
        endstopped_map,
        median_wavelength,
        chain_max_gap_factor,
        chain_endstop_max,
        orientations,
        integration,
        sfs,
        link_support_min,
    )
    if g["n"] == 0:
        return []
    # [U4 / CH-1] One structural mechanism owns junction separation for BOTH
    # entry points. Before this, the ordinary path applied a second, local
    # >120-degree turn cutter inside `_chains_from`, which could not fire on a
    # 90-degree T-junction and left the two entry points disagreeing.
    tree, keys, _cuts, cut_keys = _apply_junction_split(g)
    # [FIX-6/U3c] mint T-contacts from the cuts (transversality +
    # support gated); reset on every call beside the bridge ledger.
    global LAST_T_CONTACTS
    LAST_T_CONTACTS = (_t_contacts_from_cuts(g, tree, _cuts)
                       if _cuts else [])
    g["t_contacts"] = LAST_T_CONTACTS
    closure_keys = set(g.get("geo_keys", ())) - cut_keys
    comps = _components_of(tree, g["n"], keep_isolated=True)
    return _chains_from(
        g, comps, tree, keys, chain_min_peaks, closure_keys=closure_keys
    )
```

### `contours_ownership/chain_polylines.py:610-623` — def `chain_is_closed`

```python
def chain_is_closed(det: Any) -> bool:
    """Whether a PEAK_CHAIN detection reports itself as a closed ring.

    The flag is the chain's OWN closure slot (slot 3 of the six PEAK_CHAIN
    slots), measured by the chain lens from the total turning of the chain
    (the Hopf Umlaufsatz test). It is not inferred from a region.
    """
    try:
        q = det.sigma.quantized
        if len(q) < 4:
            return False
        return float(q[3]) >= 0.5
    except Exception:
        return False
```

### `contours_ownership/chain_polylines.py:626-650` — def `chain_polylines`

```python
def chain_polylines(
    dets: Optional[List[Any]],
    anchor_positions: Optional[Dict[Any, Any]],
    with_closure: bool = False,
) -> Dict[Any, Any]:
    """anchor -> ordered polyline, one per PEAK_CHAIN (a contour FRAGMENT).

    The chain's member order IS the polyline's order, so the polyline is
    determined by the field rather than by a drawing routine, and the chain's
    own closure slot says whether it is a ring. There is no region, no chord
    envelope and no entity here: a fragment is what it is.

    `with_closure=True` returns `anchor -> (polyline, closed)`.
    """
    out: Dict[Any, Any] = {}
    for det in (dets or ()):
        pts = chain_polyline(det, anchor_positions)
        if not pts:
            continue
        closed = chain_is_closed(det)
        if with_closure:
            out[det.alpha] = (close_polyline(pts, closed), closed)
        else:
            out[det.alpha] = pts
    return out
```

### `contours_ownership/chain_polylines.py:293-395` — def `order_ring_positions`

```python
def order_ring_positions(pts: List[Tuple[float, float]],
                         indices: Optional[List[int]] = None,
                         link_order: Optional[List[int]] = None
                         ) -> Optional[List[int]]:
    """Traversal order for a closed ring of points, or None if not a ring.

    Why this exists
    ---------------
    A closed ring MUST be read in traversal order. `form_chains` emits a
    ring in the traversal order of the fundamental cycle it was detected
    from; the emission order IS the link order ([Ruling 1 / Part B.1]).
    When a caller has exactly that sequence, pass it as `link_order` and
    no geometry is consulted. This function exists for producers that
    do NOT carry the link order: then the contour order is recovered
    from positions alone, which is impossible to guarantee for a thin
    outline, so it is best-effort and may return None.

    Historically (before Part B.1) rings were reported as `sorted(members)`
    -- index order -- and this function rescued the contour from that. The
    sorted-members report is gone; the link order is preserved end to end.

    Method (no thresholds)
    ----------------------
    Each point's two NEAREST neighbours are taken as its ring adjacency.
    That is parameter-free: there is no distance cutoff to tune, and it
    reduces exactly to ring topology for any ring sampled finely enough to
    be a ring at all. Traversal starts at the lowest point under the same
    (x, y, ...) key form `form_chains` uses for D7 tie-breaking, and the
    first step goes toward the lower-index of that point's two neighbours.

    [Ruling 1 / Part B.1] `link_order`, when supplied, is the traversal
    the chain was BUILT with (the emission order of the chaining engine,
    i.e. the traversal of the contour). Spatial coordinates alone cannot
    resolve the sequence of a 6 px-wide outline, so when a valid link
    order is in hand it is used; the geometry below exists only as the
    fallback for producers that do not carry one. It must be a permutation
    of the point positions and is accepted only when it passes
    `_valid_ring_order` (distinct points, simple polygon, positive area,
    total turning +/-2*pi); otherwise the reconstruction runs as before.
    No threshold is introduced either way.

    `indices` supplies the FIELD peak index of each entry, used for that
    tie-break. It defaults to list position, which is only meaningful when
    the caller is passing a list already in a stable order -- callers that
    can permute the list must pass the real indices so the break is a
    function of the data rather than of arrival order. Later steps continue
    the cycle; where two unvisited continuations tie, the lower index wins,
    keeping the order deterministic.

    [SPEED] The traversal is a PURE function of (points, indices,
    link_order) [Build L / #13: the memo key includes link_order], and the
    four callers that need it (chain_formation, chain_flanks,
    fragment_ownership, anti_phase) ask for the SAME ring of the SAME chain
    up to four times per closed chain. The result is therefore memoised on
    the exact (points, indices, link_order) triple [Build L / #13]. The key is the point coordinates
    THEMSELVES, not their identity, so a re-derived chain with the same
    geometry hits the cache; the returned list is a copy, so a consumer that
    mutated it could not corrupt the cache. The cache is bounded and
    FIFO-evicted.
    """
    n = len(pts)
    if n < 3:
        return None
    if indices is None:
        indices = list(range(n))
    if len(indices) != n:
        return None

    #: [Build L / #13] the memo key MUST include link_order: the
    #: result is a function of (points, indices, link_order), not of
    #: (points, indices) alone.  Keying on the pair alone would serve
    #: a link-order-derived traversal to a geometry-only caller (and
    #: vice versa) for identical geometry.
    _lo_key = (tuple(int(i) for i in link_order)
               if link_order is not None else None)
    key = (tuple((float(p[0]), float(p[1])) for p in pts),
           tuple(int(i) for i in indices), _lo_key)
    cached = _RING_ORDER_CACHE.get(key, _RING_ORDER_MISS)
    # [Audit] a cache hit on the exact (points, indices, link_order)
    # key is already the validated answer for this call: return it
    # cleanly BEFORE re-running _valid_ring_order on a cached
    # link_order (the validation result cannot differ for the same
    # key, so the re-check only burned time).
    if cached is not _RING_ORDER_MISS:
        return list(cached) if cached is not None else None
    if link_order is not None:
        lo = [int(i) for i in link_order]
        if (len(lo) == n and sorted(lo) == list(range(n))
                and _valid_ring_order(pts, lo)):
            order = lo
            if len(_RING_ORDER_CACHE) >= _RING_ORDER_CACHE_MAX:
                for k in list(_RING_ORDER_CACHE.keys())[:1]:
                    _RING_ORDER_CACHE.pop(k, None)
            _RING_ORDER_CACHE[key] = order
            return list(order)

    order = _order_ring_positions_uncached(pts, indices)
    if len(_RING_ORDER_CACHE) >= _RING_ORDER_CACHE_MAX:
        # FIFO eviction: drop the oldest entry.
        for k in list(_RING_ORDER_CACHE.keys())[:1]:
            _RING_ORDER_CACHE.pop(k, None)
    _RING_ORDER_CACHE[key] = order
    return list(order) if order is not None else None
```

### `contours_ownership/contour_field.py:244-280` — def `field_fingerprint`

```python
def field_fingerprint() -> Tuple:
    """Constants that determine field_from_luminance's output.

    Folded into the observation-attached field cache key so a flag/constant
    change -- or a different input luminance (e.g. grayscale vs colour) -- can
    never return a stale cached field.
    """
    return (
        _FIELD_FORMULA_VERSION,
        _FRONT_END_REF_DIAGONAL_PX,
        _GABOR_N_THETA, _GABOR_N_SF, _GABOR_SF_MIN, _GABOR_SF_MAX,
        _GABOR_SIGMA_X_FRAC, _GABOR_ASPECT,
        _GABOR_KERNEL_SIZE_FROM_MAX_SIGMA, _GABOR_KERNEL_MAX,
        _DIVISIVE_SIGMA, _DIVISIVE_POOL_RADIUS, _DIVISIVE_POOL_SIGMA,
        # [M57 / 3.4] the orientation-selective divisor's own constants: a change to any of them
        # changes every normalised response, so no cached field may survive it.
        float(_p("DIVISIVE_SIGMA_THETA", 1.2)), float(_p("DIVISIVE_SIGMA_SF", 0.8)),
        float(_p("DIVISIVE_W_SPATIAL", 0.7)), float(_p("DIVISIVE_W_CROSS", 0.3)),
        bool(getattr(P, "FIELD_DIVISIVE_THETA_SELECTIVE", True)),
        _AF_LONGITUDINAL_MULT, _AF_PERP_FRAC, _AF_MAX_DELTA_THETA,
        _AF_SIGMA_THETA, _AF_GAIN,
        _COCIRCULAR_WIDE_SIGMA_FRAC, _COCIRCULAR_WEIGHT,
        _CURV_GRAD_FLOOR_FRAC,
        _CURV_EPS_FRAC,
        _PEAK_RIDGE_SPACING_FRAC, _SPACING_PERP_FRAC,
        _PEAK_MIN_INTEGRATION_FRAC, _PEAK_MIN_INTEGRATION_ABS,
        _FIELD_MIN_INTERIOR_FRAC, _ENDSTOP_MAX_RADIUS_FRAC,
        _CURVATURE_MAX_RADIUS_FRAC, _FFT_KERNEL_THRESHOLD,
        _PEAK_BORDER_MARGIN_PX, _RIDGE_NMS_EPS_FRACS,
        _FIELD_THREADS,
        float(_p("ENDSTOP_ENERGY_K", 3.0)),
        float(_p("ENDSTOP_EPS_Q", 0.00595069462503979)),
        # [T4/PART1] The sub-pixel peak-position flag changes the peak dict
        # (adds x_sub/y_sub), so it must fold into the cache key or a cached
        # field would return peaks without the refined positions.
        bool(_p("FE_SUBPIXEL_PEAK_POS", False)),
    )
```

### `contours_ownership/contour_field.py:1608-1740` — def `field_from_luminance`

```python
def field_from_luminance(
    lum: np.ndarray, scale: Optional[float] = None,
    v1_triple: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Dict:
    """Run the full field pipeline on a luminance image.

    Returns a dict with: simple, complex, phase, integration,
    integration_driving, endstop, curvature_signed, bend_angle, peaks, scale,
    sfs.  The arrays are shared with the one-entry cache (read-only by
    contract); `peaks` and `sfs` are cloned per call.
    """
    lum = np.asarray(lum)
    # [U25 C11] An empty/3-D/non-finite plane must fail HERE, not inside the
    # cache key: a NaN luminance poisons the key (NaN != NaN, so every call
    # misses) and a 3-D plane silently reads as a stack of rows.
    # [A5#9] An EMPTY plane passes the isfinite test, gives scale = 0 and
    # reaches GaborBank.build_default(scale=0).
    if lum.ndim != 2 or lum.size == 0:
        raise ValueError(
            "field_from_luminance expects a non-empty 2-D luminance plane, "
            "got shape %r" % (lum.shape,))
    if not np.all(np.isfinite(lum)):
        raise ValueError(
            "field_from_luminance expects finite luminance (NaN/inf found)")
    if lum.dtype != np.float32:
        lum = lum.astype(np.float32)
    H, W = lum.shape
    if scale is None:
        scale = front_end_scale(H, W)
    scale = float(scale)
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError("scale must be positive and finite, got %r" % (scale,))

    # [SPEED] Same (luminance, scale, constants) -> same field, by
    # construction (the field is a pure function of those three).
    # [M60 / AUDIT A1] The cache key must cover the INPUT ACTUALLY USED.
    #
    # Once a caller-supplied triple is accepted, the field is a function of that
    # triple and not of `lum` alone. Keying on luminance only would serve the
    # previous triple's field for the same frame -- the same class of bug the
    # one-entry V1 cache had. The triple contributes a digest of its complex
    # energy (the array the field is built from).
    cache_key = _field_cache_key(lum, scale)
    if v1_triple is not None:
        # [Build F3 / #10] key on ALL THREE components (simple, complex,
        # phase), not just complex: the field consumed below is built
        # from the whole triple (phase drives peak descriptors), so a
        # triple differing only in simple/phase must not hit this entry.
        cache_key = cache_key + tuple(
            hashlib.blake2b(
                np.ascontiguousarray(np.asarray(comp, dtype=np.float32)
                                     ).tobytes(), digest_size=16).digest()
            for comp in v1_triple)
    hit = _FIELD_CACHE.get(cache_key)
    if hit is not None:
        # [U25 C7] The arrays are shared (the consumers only read them); the
        # peak dicts AND the sfs list are cloned, so a consumer that mutated
        # either cannot corrupt the cached field.
        return _clone_result(hit)

    # [A5#2] Fetch the bank WITHOUT passing it on: `v1_responses` uses the O5
    # raw-response cache only for the DEFAULT bank, and passing `bank=` made
    # every call miss it, recomputing 120 convolutions per frame.
    bank = _get_bank(scale)
    _check_field_bank(bank)
    # [M60 / AUDIT A1] A TRIPLE THE OBSERVATION ALREADY OWNS WINS.
    #
    # `v1_responses` consults `_V1_RESPONSE_CACHE`, a ONE-ENTRY dict that clears
    # itself on every write. The settle loop's throwaway coarse pass evicted the
    # full-resolution entry, so this call missed the cache and recomputed the
    # contour field from LUMINANCE ONLY -- silently discarding the chromatic
    # max-combine the front end had already computed, and making isoluminant
    # boundaries invisible to CONTOUR_PEAK, PEAK_CHAIN, BorderOwnership, Corner
    # and RegionShape. The observation's own triple cannot be evicted by another
    # object's constructor, so when it is available it is used directly.
    #
    # The arrays are contractually read-only here (the same contract the one-entry
    # cache already relies on): consumers read simple/complex/phase and never
    # mutate them, and `_clone_result` clones the peak dicts and sfs list per call.
    if v1_triple is not None:
        _s, _c, _p = (np.asarray(x, dtype=np.float32) for x in v1_triple)
        # A triple measured on a different frame is not this frame's field: fall
        # back rather than serve a field at the wrong resolution. The spatial
        # axes are the LAST two for both arrays (simple is
        # (n_theta, n_sf, 2, H, W), complex/phase are (n_theta, n_sf, H, W)).
        if _c.shape[-2:] == (H, W) and _s.shape[-2:] == (H, W):
            simple, complex_raw, phase = _s, _c, _p
        else:
            simple, complex_raw, phase = v1_responses(lum, scale=scale)
    else:
        simple, complex_raw, phase = v1_responses(lum, scale=scale)
    # [M57 / 3.4] THE ARM IS THE DECLARED SWITCH, not a bare default: the flat sum is the
    # measurement arm (what the tree did before the repair) and the orientation-selective pool is
    # the shipped one.  Reading it here is what makes an A/B on the same frame possible.
    complex_ = divisive_normalize(
        complex_raw, scale=scale,
        theta_selective=bool(getattr(P, "FIELD_DIVISIVE_THETA_SELECTIVE", True)))

    sfs = np.geomspace(
        _GABOR_SF_MIN / max(scale, 1e-6),
        _GABOR_SF_MAX / max(scale, 1e-6),
        _GABOR_N_SF,
    ).astype(np.float32)
    wavelength_mean = _median_wavelength(sfs)
    cocirc = cocircular_context(complex_, wavelength_mean)

    integration, endstop, integration_driving = integration_field(
        complex_, sfs, cocircular_wide=cocirc,
    )
    curvature_signed, bend_angle = curvature_field(
        integration, wavelength_mean, lum=lum)
    peaks = extract_peaks(
        integration, endstop, curvature_signed, bend_angle,
        complex_, phase, sfs,
        border_margin_px=_border_margin_px(bank),
        raw_energy=complex_raw,
    )
    result = {
        "simple": simple,
        "complex": complex_,
        "phase": phase,
        "integration": integration,
        "integration_driving": integration_driving,
        "endstop": endstop,
        "curvature_signed": curvature_signed,
        "bend_angle": bend_angle,
        "peaks": peaks,
        "scale": float(scale),
        "sfs": sfs.tolist(),
    }
    _FIELD_CACHE.clear()
    _FIELD_CACHE[cache_key] = result
    return _clone_result(result)
```

### `contours_ownership/contour_field.py:339-343` — def `front_end_scale`

```python
def front_end_scale(h: int, w: int) -> float:
    """Image-diagonal ratio versus the reference. 1.0 at 256x256."""
    return math.hypot(float(h), float(w)) / max(
        _FRONT_END_REF_DIAGONAL_PX, 1e-6
    )
```

### `contours_ownership/contour_field.py:433-473` — def `v1_responses`

```python
def v1_responses(
    lum: np.ndarray,
    scale: float = 1.0,
    bank: Optional[GaborBank] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """V1 simple, complex, and phase responses.

    simple  : (n_theta, n_sf, 2, H, W) float32 — even and odd
    complex : (n_theta, n_sf, H, W)    float32 — sqrt(even^2 + odd^2)
    phase   : (n_theta, n_sf, H, W)    float32 — atan2(odd, even)
    """
    # [U25 C8] One bank helper, and the raw-response cache is only valid for
    # the DEFAULT bank: its key is (luminance, scale, parameter fingerprint) and
    # carries no identity for a caller-supplied bank, so caching a custom bank's
    # triple would serve the default bank's response for the same luminance.
    bank = _get_bank(scale, bank)
    n_theta, n_sf, n_phase = bank.kernels.shape[:3]
    H, W = lum.shape
    simple = np.zeros((n_theta, n_sf, n_phase, H, W), dtype=np.float32)
    tasks = [
        (it, isf, ip)
        for it in range(n_theta)
        for isf in range(n_sf)
        for ip in range(n_phase)
    ]
    workers = min(_FIELD_THREADS, len(tasks)) if tasks else 1
    if workers > 1:
        def _convolve_one(task: Tuple[int, int, int]) -> None:
            simple[task] = _convolve_same(lum, bank.kernels[task])
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_convolve_one, tasks))
    else:
        for task in tasks:
            simple[task] = _convolve_same(lum, bank.kernels[task])
    complex_ = np.sqrt(
        simple[:, :, 0].astype(np.float32) ** 2
        + simple[:, :, 1].astype(np.float32) ** 2
    )
    phase = np.arctan2(simple[:, :, 1], simple[:, :, 0])
    out = (simple, complex_.astype(np.float32), phase.astype(np.float32))
    return out
```

### `contours_ownership/contour_peak.py:198-332` — def `peaks_to_contour_peak_detections`

```python
def peaks_to_contour_peak_detections(
    peaks: List[Dict],
    anchor_allocator: Callable[[int, int], Any],
    anchor_positions: Dict,
    extraction_scale: float,
    preserve_input_order: bool = False,
    t: int = 0,
) -> List[Detection]:
    """Field peak dicts -> one CONTOUR_PEAK Detection per peak.

    Anchor is supplied by `anchor_allocator(y, x)`; the caller owns the
    allocator and `anchor_positions`. `anchor_positions` is written here only so
    that later callers (e.g. Position detections) can share the same anchors.

    `extraction_scale` is accepted for signature compatibility with the other
    adapters and is NOT used: CONTOUR_PEAK carries no spatial extent, and the
    bin edges above are absolute rather than scale-relative so that a peak
    means the same thing at every image size.
    """
    # Chain membership refers to the original field-list index, not sorted order.
    ordered = list(peaks) if preserve_input_order else sorted(
        peaks,
        key=lambda p: (int(p.get("y", 0)), int(p.get("x", 0)),
                       float(p.get("theta", 0.0))),
    )

    out: List[Detection] = []
    for pk in ordered:
        y = int(pk.get("y", 0))
        x = int(pk.get("x", 0))
        anchor = anchor_allocator(y, x)
        if anchor is None:
            continue

        # [T4/PART1] Sub-pixel position when FE_SUBPIXEL_PEAK_POS is on.
        # The anchor identity stays the integer grid site (anchor_allocator
        # above); only the (x, y) written to the position map is the
        # parabolic-interpolated maximum of the response field.
        if bool(getattr(P, "FE_SUBPIXEL_PEAK_POS", False)):
            _px = float(pk.get("x_sub", x))
            _py = float(pk.get("y_sub", y))
        else:
            _px = float(x)
            _py = float(y)
        anchor_positions[anchor] = (_px, _py)

        theta_idx = int(pk.get("theta_idx", 0)) % 12
        sf_idx = int(pk.get("sf_idx", 0))
        phase_bin = int(pk.get("phase_bin", 0)) % 4
        # [P1-7] THE END-STOP SLOT IS AN INDEX, NOT A GRADIENT.
        #
        # The field's end-stop array is GRADED (the normalised |forward -
        # backward| of the terminator's channel); the slot's flag says only
        # "this terminator is above half its channel's asymmetry". The
        # graded magnitude is computed by the field and carried on the peak
        # ("endstop_magnitude"), so the flag is the INDEX of a measurement
        # the system holds, not a stand-in for one.
        #
        # The POPULATION cannot carry it yet: the class' population layout
        # (core.registries.POPULATION_AXES) declares one axis per graded
        # quantity and is owned by core/registries.py, which this mission
        # does not edit. Appending an axis from the emitter would (a) make
        # `population_for_bins("CONTOUR_PEAK", ...)` zip the axes onto the
        # bins in the WRONG order (the bins' order is theta, sf, curvature,
        # bend, phase, end-stop, strength, coherence -- the axes' order is
        # not that), and (b) silently disable the graded comparison for the
        # class (the layout arity would disagree). The measurement is
        # therefore carried on the peak and available to every reader of
        # the peak dict; the flag stays the index.
        endstop_flag = 1 if int(pk.get("endstop_flag", 0)) else 0
        # Curvature is a SIGNED axis over [-CURV_CLIP, +CURV_CLIP]; the centre is
        # continuous and the bin is its floor (population + index agree).
        curv_bin = _floor_bin(
            _signed_center(pk.get("signed_curvature"), CURV_CLIP, N_CURV_BINS),
            N_CURV_BINS)
        bend_bin = _floor_bin(
            _unsigned_center(pk.get("bend_angle"), BEND_CLIP, N_BEND_BINS),
            N_BEND_BINS)
        strength_bin = _floor_bin(
            _unsigned_center(pk.get("integration_strength"), STRENGTH_CLIP,
                             N_STRENGTH_BINS), N_STRENGTH_BINS)
        coherence_bin = _floor_bin(
            _unsigned_center(pk.get("coherence"), COHERENCE_CLIP,
                             N_COHERENCE_BINS), N_COHERENCE_BINS)

        quantized = (
            float(theta_idx),
            float(sf_idx),
            float(curv_bin),
            float(bend_bin),
            float(phase_bin),
            float(endstop_flag),
            float(strength_bin),
            float(coherence_bin),
        )

        sigma = TypedSignature(
            kind="CANONICAL",
            class_=CLASS_PEAK,
            relation=RELATION_PEAK,
            quantized=quantized,
            population=build_peak_population(pk),
        )

        # z is a CONFIDENCE in [0, 1]. The raw field value is NOT normalised:
        # measured over 2643 peaks from 5 real ETH-80 images it runs from
        # 0.029 (min) through 17.015 (p50) to 25.446 (max), so clamping it
        # to [0, 1] reported z = 1.0 for EVERY peak -- a constant, not a
        # confidence. The confidence is now the measured strength normalised
        # by the range the field actually produces:
        # core.registries.CONTOUR_PEAK_STRENGTH_Z_SCALE = 25.0, the measured
        # upper bound rounded down, so a peak at or above the observed
        # maximum saturates at z = 1.0 and the median peak (17.0) reports
        # z ~ 0.68.
        # The strength SLOT's own clip (STRENGTH_CLIP = 20.0) is untouched:
        # the bin edge is a question about the measurement's resolution, the
        # confidence is a question about how much evidence there is.
        strength = pk.get("integration_strength", 0.0)
        if not isinstance(strength, (int, float)) or \
                not math.isfinite(float(strength)):
            strength = 0.0
        z = float(min(max(strength / CONTOUR_PEAK_STRENGTH_Z_SCALE,
                          Z_CLAMP_LO), Z_CLAMP_HI))

        out.append(Detection(
            k=K_PEAK,
            source_layer=1,
            scale=0,
            sigma=sigma,
            alpha=anchor,
            z=z,
            t=t,
            rho=(("entity", anchor, 0, "+"),),
        ))
    return out
```

### `contours_ownership/contour_structure.py:168-243` — def `_detect_t_junctions`

```python
def _detect_t_junctions(
    regions: List[Dict[str, Any]], *, scale: float = 1.0
) -> List[Tuple[int, int, Tuple[float, float], float]]:
    """[v9] Geometric T-junction detection. Returns
    [(stem_region_idx, top_region_idx, contact_point, confidence)].

    [FIX-6/CO-19] pixel-denominated thresholds (max gap, min foreign arc)
    scale with the front-end scale -- at 512px the old unscaled 6px gap /
    10px arc demanded a far tighter contact than the same physical
    junction at 256px.  Closed stems are skipped: a closed polyline has
    no endpoint, so it cannot terminate on a bar (its "ends" are the
    same point twice)."""
    sc = max(float(scale), 1e-3)
    max_gap = P.T_JUNCTION_MAX_GAP * sc
    min_arc = P.T_JUNCTION_MIN_FOREIGN_ARC * sc
    tjs: List[Tuple[int, int, Tuple[float, float], float]] = []
    for i, r_stem in enumerate(regions):
        poly_stem = r_stem.get("boundary_polyline", [])
        if not poly_stem or len(poly_stem) < 2:
            continue
        if bool(r_stem.get("is_closed", False)) or (
                len(poly_stem) >= 2
                and math.hypot(float(poly_stem[0][0]) - float(poly_stem[-1][0]),
                               float(poly_stem[0][1]) - float(poly_stem[-1][1])) <= 1e-6):
            continue        # closed stem: no endpoint to terminate on a bar
        for is_start in (True, False):
            pt = poly_stem[0] if is_start else poly_stem[-1]
            tan_stem_in = _tangent_at(poly_stem, at_start=is_start)
            tan_stem_out = (tan_stem_in + math.pi) % (2.0 * math.pi)
            for j, r_top in enumerate(regions):
                if i == j:
                    continue
                poly_top = r_top.get("boundary_polyline", [])
                if not poly_top or len(poly_top) < 2:
                    continue
                top_arc = _polyline_arc_length(poly_top)
                if top_arc < min_arc:
                    continue
                best_d = float("inf")
                best_idx = -1
                for k, q in enumerate(poly_top):
                    dd = math.sqrt(
                        (pt[0] - q[0]) ** 2 + (pt[1] - q[1]) ** 2
                    )
                    if dd < best_d:
                        best_d = dd
                        best_idx = k
                if best_d > max_gap:
                    continue
                lo = max(0, best_idx - 3)
                hi = min(len(poly_top) - 1, best_idx + 3)
                if hi - lo < 1:
                    continue
                p_lo, p_hi = poly_top[lo], poly_top[hi]
                tan_top = math.atan2(
                    p_hi[1] - p_lo[1], p_hi[0] - p_lo[0]
                )
                ang = abs(_angle_diff(tan_stem_out, tan_top))
                ang = min(ang, math.pi - ang)
                perp_dev = abs(ang - math.pi / 2.0)
                if perp_dev > P.T_JUNCTION_MAX_PERP_DEV:
                    continue
                gap_conf = 1.0 - best_d / max_gap
                perp_conf = 1.0 - perp_dev / P.T_JUNCTION_MAX_PERP_DEV
                len_conf = min(
                    1.0, top_arc / (2.0 * min_arc)
                )
                confidence = gap_conf * perp_conf * len_conf
                if confidence < P.OCCLUSION_MIN_CONFIDENCE:
                    continue
                contact_pt = (
                    (pt[0] + poly_top[best_idx][0]) / 2.0,
                    (pt[1] + poly_top[best_idx][1]) / 2.0,
                )
                tjs.append((i, j, contact_pt, confidence))
    return tjs
```

### `contours_ownership/contour_structure.py:245-437` — def `_detect_vertex_junctions`

```python
def _detect_vertex_junctions(
    regions: List[Dict[str, Any]], *, scale: float = 1.0
) -> List[Tuple[str, Tuple[float, float], float]]:
    """[Build C1] Geometric 3D-vertex / corner junction detection over the
    observation's own boundary polylines.

    Returns ``[(subtype, contact_point, confidence)]`` with subtype in
    ``{"Y", "L", "ARROW"}``.  Every candidate is read from contour geometry:

    * ``L`` -- one polyline turns sharply with support on both arms, OR two
      contour endpoints meet at a non-collinear angle;
    * ``Y`` -- three contour arms converge at one point with no collinear pair
      and every angular gap <= pi;
    * ``ARROW`` -- three arms converge with one gap > pi (all arms in one
      half-plane, a crow's foot).

    Three-arm clusters with a collinear pair are T-junctions and are left to
    :func:`_detect_t_junctions`.  Coordinates follow the boundary polyline
    convention ``(x, y)``; pixel thresholds scale with the front-end scale.
    """
    sc = max(float(scale), 1e-3)
    span = max(2, int(round(6.0 * sc)))
    join_tol = max(4.0, 10.0 * sc)
    min_arm = max(2.0, 3.0 * sc)
    turn_min = 0.45                      # rad (~26 deg)
    arm_cluster_tol = 0.35               # rad (~20 deg)
    collinear_tol = 0.35                 # rad (~20 deg)
    min_conf = 0.30

    lines: List[Tuple[int, List[Tuple[float, float]], bool]] = []
    for idx, region in enumerate(regions):
        if not isinstance(region, dict):
            continue
        raw = region.get("boundary_polyline")
        if not raw or len(raw) < 4:
            continue
        pts: List[Tuple[float, float]] = []
        for p in raw:
            try:
                x, y = float(p[0]), float(p[1])
            except (TypeError, ValueError, IndexError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                pts.append((x, y))
        if len(pts) < 4:
            continue
        closed = (math.hypot(pts[0][0] - pts[-1][0],
                             pts[0][1] - pts[-1][1]) <= 1e-6
                  or bool(region.get("is_closed")))
        lines.append((idx, pts, closed))

    cands: List[Tuple[str, float, float, float]] = []   # subtype, x, y, conf

    # 1. Interior sharp bends on each polyline -> L.
    for _idx, pts, _closed in lines:
        n = len(pts)
        if n < 2 * span + 1:
            continue
        for i in range(span, n - span):
            ax = pts[i][0] - pts[i - span][0]
            ay = pts[i][1] - pts[i - span][1]
            bx = pts[i + span][0] - pts[i][0]
            by = pts[i + span][1] - pts[i][1]
            la = math.hypot(ax, ay)
            lb = math.hypot(bx, by)
            if la < min_arm or lb < min_arm:
                continue
            turn = math.atan2(abs(ax * by - ay * bx), ax * bx + ay * by)
            if turn < turn_min:
                continue
            conf = min(1.0, turn / (math.pi / 3.0))
            cands.append(("L", pts[i][0], pts[i][1], float(conf)))

    # 2. Endpoint convergence clusters -> L / Y / ARROW.
    ends: List[Tuple[float, float, float, int]] = []    # x, y, outward ang, line
    arm_span = max(2, min(span, 3))
    for idx, pts, closed in lines:
        if closed:
            continue
        arc = _polyline_arc_length([(int(p[0]), int(p[1])) for p in pts])
        if arc < max(2.0, 4.0 * sc):
            continue
        for at_start in (True, False):
            if at_start:
                p = pts[0]
                q = pts[min(arm_span, len(pts) - 1)]
            else:
                p = pts[-1]
                q = pts[max(0, len(pts) - 1 - arm_span)]
            dx, dy = p[0] - q[0], p[1] - q[1]
            if math.hypot(dx, dy) < 1e-9:
                continue
            # Outward direction: from the contour interior toward the endpoint.
            ang = math.atan2(dy, dx) % (2.0 * math.pi)
            ends.append((float(p[0]), float(p[1]), float(ang), int(idx)))
    ends.sort(key=lambda e: (round(e[0], 6), round(e[1], 6),
                             round(e[2], 6), e[3]))

    m = len(ends)
    parent = list(range(m))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for i in range(m):
        for j in range(i + 1, m):
            if ends[i][3] == ends[j][3]:
                continue
            if math.hypot(ends[i][0] - ends[j][0],
                          ends[i][1] - ends[j][1]) <= join_tol:
                _union(i, j)
    groups: Dict[int, List[int]] = {}
    for i in range(m):
        groups.setdefault(_find(i), []).append(i)

    for root in sorted(groups):
        grp = groups[root]
        if len(grp) < 2:
            continue
        xs = [ends[k][0] for k in grp]
        ys = [ends[k][1] for k in grp]
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        # Merge duplicate/parallel arm directions (same side of the point).
        arms: List[float] = []
        for k in grp:
            a = ends[k][2]
            if any(abs(math.atan2(math.sin(a - b), math.cos(a - b)))
                   < arm_cluster_tol for b in arms):
                continue
            arms.append(a)
        n_arms = len(arms)
        if n_arms < 2 or n_arms > 3:
            continue
        arms.sort()
        gaps = [((arms[(i + 1) % n_arms] - arms[i]) % (2.0 * math.pi))
                for i in range(n_arms)]
        mean_d = sum(math.hypot(x - cx, y - cy)
                     for x, y in zip(xs, ys)) / len(grp)
        compact = max(0.0, min(1.0, 1.0 - mean_d / max(join_tol, 1e-9)))
        compact_factor = 0.75 + 0.25 * compact
        if n_arms == 2:
            bend = min(gaps[0], 2.0 * math.pi - gaps[0])
            # Nearly opposite arms are a broken straight continuation, not a vertex.
            if bend > math.pi - collinear_tol:
                continue
            dev = math.pi - bend
            conf = min(1.0, dev / (math.pi / 3.0)) * compact_factor
            if conf >= min_conf:
                cands.append(("L", cx, cy, float(conf)))
        else:  # n_arms == 3
            # A collinear pair is a T-junction (handled by _detect_t_junctions).
            if any(abs(g - math.pi) < collinear_tol for g in gaps):
                continue
            balance = min(gaps) / (2.0 * math.pi / 3.0)
            # [FIX-6/CO-20] balance floor: at balance -> 0 the conf
            # formula gives 0.4 * compact_factor >= 0.4 * 0.75 = 0.30
            # == min_conf -- a degenerate 3-arm cluster (two arms nearly
            # coincident) passed the 3-arm gate for free.  Require the
            # tightest angular gap to span at least a quarter of the
            # ideal 120deg before this counts as a 3-arm vertex.
            if balance < 0.25:
                continue
            conf = min(1.0, 0.4 + 0.6 * balance) * compact_factor
            if max(gaps) > math.pi + collinear_tol:
                subtype = "ARROW"
            else:
                subtype = "Y"
            if conf >= min_conf:
                cands.append((subtype, cx, cy, float(conf)))

    # 3. Deterministic non-maximum suppression (keep highest confidence).
    prio = {"Y": 2, "ARROW": 2, "L": 1}
    cands.sort(key=lambda c: (-round(c[3], 9), -prio.get(c[0], 0),
                              round(c[2], 6), round(c[1], 6), c[0]))
    nms_r = max(2.5, 5.0 * sc)
    kept: List[Tuple[str, Tuple[float, float], float]] = []
    for subtype, x, y, conf in cands:
        if conf < min_conf:
            continue
        if any(math.hypot(x - kx, y - ky) <= nms_r
               for _s, (kx, ky), _c in kept):
            continue
        kept.append((subtype, (float(x), float(y)), float(conf)))
    return kept
```

### `contours_ownership/contour_structure.py:452-682` — def `_extract_association_field_contours`

```python
def _extract_association_field_contours(
    complex_energy: np.ndarray,
    bank_theta: np.ndarray,
    bank_sf: np.ndarray,
    h: int,
    w: int,
) -> List[Dict[str, Any]]:
    """Extract continuous curvilinear contours from oriented energy via association fields.

    Field, Hayes & Hess (1993): Collinear and co-circular integration along
    the edge tangent ridge (orthogonal to Gabor carrier orientation).

    [Scale-relative] Pixel-denominated constants (sigma_dist, min_length,
    max_seeds, closure distance) are scaled by _front_end_scale(h, w); the
    normalised/angular ones are resolution-independent and left as-is.
    """
    scale = _front_end_scale(h, w)
    min_len = getattr(P, "CONTOUR_MIN_LENGTH", 12) * scale
    s_theta = getattr(P, "CONTOUR_SIGMA_THETA", 0.45)
    s_dist = getattr(P, "CONTOUR_SIGMA_DIST", 3.5) * scale
    p_cos = getattr(P, "CONTOUR_COS_POWER", 2.0)
    s_thresh = getattr(P, "CONTOUR_STRENGTH_THRESHOLD", 0.12)
    max_steps = getattr(P, "CONTOUR_MAX_TRACING_STEPS", 350)
    max_seeds = max(1, int(round(getattr(P, "CONTOUR_MAX_SEEDS", 180) * scale)))

    nt = len(bank_theta)

    # 1. Energy pooling and dominant carrier orientation
    energy_over_sf = complex_energy.max(axis=1)  # (nt, H, W)
    strength_map = energy_over_sf.max(axis=0).astype(np.float64)  # (H, W)
    carrier_idx = np.argmax(energy_over_sf, axis=0)  # (H, W)

    # [Front-end fix 2026-10-10] Global-max normalisation let the frame-edge
    # convolution artifacts (the reflect-padded lowest-SF kernel manufactures
    # ridges at ~3*sigma_x inside the border) set the reference, so a small
    # object's edge energy was diluted below CONTOUR_STRENGTH_THRESHOLD and it
    # vanished entirely -- measured on the synthetic zoom sweep: a disc at
    # r <= 0.20 of a 256^2 frame yielded ZERO contours. Normalise against a
    # high percentile of the INTERIOR, with the border margin taken from the
    # lowest-SF kernel's support (scale-relative via _front_end_scale).
    sf_min = float(np.min(bank_sf)) if len(bank_sf) else P.GABOR_SF_MIN
    # bank_sf is already scale-adjusted by GaborBank.build_default(scale), so
    # this is the EFFECTIVE kernel sigma in pixels at this resolution.
    sigma_min = P.GABOR_SIGMA_X_FRAC / max(sf_min, 1e-6)
    margin = int(max(1, math.ceil(3.0 * sigma_min)))
    margin = min(margin, max(1, (min(h, w) - 1) // 2))
    interior = strength_map[margin:h - margin, margin:w - margin]
    if interior.size == 0:
        interior = strength_map
    s_ref = float(np.percentile(interior, P.CONTOUR_INTERIOR_PERCENTILE))
    if s_ref < 1e-9:
        s_ref = float(strength_map.max())
    # [front-end fix, gate 1] Absolute floor. A percentile reference has no
    # notion of "is there structure at all": on a uniform field it normalises
    # numerical noise into ridges. Measured on a blank 256^2 frame the interior
    # p99.5 is 6.9e-07 while the hardest real small object is 2.75e-01, so the
    # floor separates the two by ~5 orders of magnitude.
    if s_ref < P.CONTOUR_MIN_ABS_STRENGTH:
        return []
    strength_norm = strength_map / s_ref

    # 2. THE BANK'S INDEX IS THE TANGENT.  [STAGE 7 / PHASE 1]
    # The dominant channel's angle, AS THE INDEX STANDS, is the boundary
    # TANGENT on this bank: measured against renderer truth on 18 synthetic
    # scenes it is a median 0.0 deg from the true tangent on every
    # axis-aligned scene (single_box 0.0, f_box_b 0.0, box_over_box 0.0) and
    # 14-45 deg on the curved ones, where a 15-deg channel quantises a
    # tangent that moves across the aperture; adding pi/2 gives a median
    # 49.5 deg with 3 % under 20 deg (diagnostics/results/
    # phase7_p1_tangent_before.txt / phase7_p1_tangent.txt).
    # The old line added pi/2 ("the Gabor carrier is normal"), which made
    # every traced polyline run ACROSS its edge: the polylines' own local
    # direction was a median 90.0 deg from truth, which is where the
    # fragment's chord -- and so `tau_angle` and the stream-2 channel index
    # -- got a constant quarter turn.  Nothing downstream is patched for it;
    # the tracer now follows the ridge it was already following.
    carrier_rad = carrier_idx.astype(np.float64) * (math.pi / float(nt))
    tangent_rad = carrier_rad % math.pi

    # 3. Dense Non-Maximum Suppression with bounded seed budget
    local_max = maximum_filter(strength_norm, size=3)
    ridge_mask = (strength_norm == local_max) & (strength_norm >= s_thresh)

    ys, xs = np.where(ridge_mask)
    if len(xs) == 0:
        return []

    ridge_seeds = [(int(x), int(y), float(strength_norm[y, x])) for x, y in zip(xs, ys)]
    ridge_seeds.sort(key=lambda s: -s[2])
    ridge_seeds = ridge_seeds[:max_seeds]

    used = np.zeros((h, w), dtype=bool)
    contours: List[Dict[str, Any]] = []

    neighbor_offsets = [
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (1, -1), (-1, 1), (-1, -1),
    ]

    def _trace_branch(start_x: int, start_y: int, heading_angle: float) -> Tuple[List[Tuple[int, int]], List[float], List[float]]:
        path: List[Tuple[int, int]] = []
        thetas: List[float] = []
        strengths: List[float] = []

        cx, cy = start_x, start_y
        curr_heading = heading_angle

        for _ in range(max_steps):
            best_next = None
            best_w = 0.0
            best_heading = curr_heading
            # [FIX-6/CO-8] a used neighbour whose tangent runs
            # near-ORTHOGONALLY to our heading is a crossing bar we
            # have run into (a T contact), not a continuation: recorded
            # so the trace can terminate ON that contact pixel instead
            # of wandering along the bar or stopping one pixel short.
            contact = None

            for dx, dy in neighbor_offsets:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < w and 0 <= ny < h):
                    continue
                if used[ny, nx]:
                    if contact is None and \
                            strength_norm[ny, nx] >= (s_thresh * 0.4):
                        _sd = math.atan2(dy, dx)
                        _dh = abs((_sd - curr_heading + math.pi)
                                  % (2.0 * math.pi) - math.pi)
                        if _dh <= (math.pi / 2.0) and \
                                _axial_angle_diff(tangent_rad[ny, nx],
                                                  curr_heading) > math.pi / 4.0:
                            contact = (nx, ny)
                    continue
                if strength_norm[ny, nx] < (s_thresh * 0.4):
                    continue

                step_dist = math.hypot(dx, dy)
                step_dir = math.atan2(dy, dx)

                # Forward cone check: must step in forward hemisphere
                d_head = abs((step_dir - curr_heading + math.pi) % (2.0 * math.pi) - math.pi)
                if d_head > (math.pi / 2.0):
                    continue

                # Tangent agreement (axial mod pi)
                n_tangent = tangent_rad[ny, nx]
                d_theta = _axial_angle_diff(n_tangent, curr_heading)

                # Association field equation
                w_assoc = (
                    math.exp(-(d_theta ** 2) / (s_theta ** 2))
                    * math.exp(-(step_dist ** 2) / (s_dist ** 2))
                    * (max(0.0, math.cos(d_head)) ** p_cos)
                    * float(strength_norm[ny, nx])
                )

                if w_assoc > best_w:
                    best_w = w_assoc
                    best_next = (nx, ny)
                    best_heading = step_dir

            if best_next is None or best_w < 0.05:
                if contact is not None:
                    # [FIX-6/CO-8] terminate ON the bar contact pixel:
                    # the stem's endpoint touches the through-contour
                    # (a T-contact).  Not marked used -- it belongs to
                    # the bar's own trace.
                    _nx, _ny = contact
                    path.append((_nx, _ny))
                    thetas.append(float(tangent_rad[_ny, _nx]))
                    strengths.append(float(strength_norm[_ny, _nx]))
                break

            nx, ny = best_next
            path.append((nx, ny))
            thetas.append(float(tangent_rad[ny, nx]))
            strengths.append(float(strength_norm[ny, nx]))
            used[ny, nx] = True

            cx, cy = nx, ny
            curr_heading = best_heading

        return path, thetas, strengths

    for sx, sy, _ in ridge_seeds:
        if used[sy, sx]:
            continue

        used[sy, sx] = True
        tan_0 = tangent_rad[sy, sx]

        # Trace both branches starting from seed
        fwd_pts, fwd_th, fwd_st = _trace_branch(sx, sy, tan_0)
        bwd_pts, bwd_th, bwd_st = _trace_branch(sx, sy, (tan_0 + math.pi) % (2.0 * math.pi))

        full_pts = list(reversed(bwd_pts)) + [(sx, sy)] + fwd_pts
        full_th = list(reversed(bwd_th)) + [float(tan_0)] + fwd_th
        full_st = list(reversed(bwd_st)) + [float(strength_norm[sy, sx])] + fwd_st

        if len(full_pts) < min_len:
            continue

        d_close = math.hypot(full_pts[0][0] - full_pts[-1][0], full_pts[0][1] - full_pts[-1][1])
        # [B6c] closure floor: tracing steps are pixel-adjacent at ANY
        # resolution (one diagonal step = sqrt(2) px), so the closure
        # gap cannot shrink below ~2px when the frame is small --
        # 3.0*scale alone reached 0.75px at 64x64 and no ring closed.
        # [FIX-4] the length floor scales too (B6c floored only the
        # distance): 16 px at reference scale is a 4-vertex ring at
        # 64x64 (scale 0.25) -- an absolute 16 blocked every small ring.
        is_closed = (d_close <= max(3.0 * scale, 2.0)
                     and len(full_pts) >= max(6, int(round(16 * scale))))
        if is_closed:
            full_pts.append(full_pts[0])
            full_th.append(full_th[0])
            full_st.append(full_st[0])

        arc_len = sum(
            math.hypot(full_pts[i+1][0] - full_pts[i][0], full_pts[i+1][1] - full_pts[i][1])
            for i in range(len(full_pts) - 1)
        )

        contours.append({
            "polyline": full_pts,
            "theta_profile": full_th,
            "strength_profile": full_st,
            "length": float(arc_len),
            "is_closed": bool(is_closed),
        })

    return contours
```

### `contours_ownership/contour_structure.py:440-450` — def `_front_end_scale`

```python
def _front_end_scale(h: int, w: int) -> float:
    """Scale of this frame relative to the calibrated reference resolution.

    Pixel-denominated front-end thresholds are multiplied by this factor and
    the Gabor cycles-per-pixel band is divided by it, so the same physical
    tuning holds at any resolution. 1.0 at the 256x256 reference frame, so
    behaviour there is unchanged. See the note on
    P.FRONT_END_REF_DIAGONAL_PX for the A/B/C experiment that motivated this.
    """
    ref = float(getattr(P, "FRONT_END_REF_DIAGONAL_PX", 362.0386719678744))
    return math.hypot(float(h), float(w)) / max(ref, 1e-6)
```

### `contours_ownership/contour_structure.py:28-44` — def `_local_edge_at`

```python
def _local_edge_at(lum, cy, cx):
    """(contrast, polarity, sharpness, orientation) at one pixel."""
    h, w = lum.shape

    def at(y, x):
        return lum[max(0, min(h - 1, y)), max(0, min(w - 1, x))]

    gx = (at(cy, cx + 1) - at(cy, cx - 1)) * 0.5
    gy = (at(cy + 1, cx) - at(cy - 1, cx)) * 0.5
    contrast = math.sqrt(gx * gx + gy * gy)
    gxx = at(cy, cx + 1) - 2 * at(cy, cx) + at(cy, cx - 1)
    gyy = at(cy + 1, cx) - 2 * at(cy, cx) + at(cy - 1, cx)
    lap = gxx + gyy
    polarity = 1.0 if lap < 0 else -1.0
    sharpness = min(1.0, abs(lap) / (contrast + 1e-6))
    orient = math.atan2(gy, gx) % math.pi
    return (contrast, polarity, sharpness, orient)
```

### `contours_ownership/depth.py:23-34` — def `_extract_member_anchors`

```python
def _extract_member_anchors(det: Detection) -> List[Any]:
    """Observation anchors of a higher-tier detection's members, in rho
    ordinal order."""
    pairs: List[Tuple[int, bytes, Any]] = []
    for role in det.rho:
        if not role or role[0] != "member":
            continue
        if len(role) < 3 or not isinstance(role[2], int):
            continue
        pairs.append((role[2], serialize_value(role[1]), role[1]))
    pairs.sort(key=lambda p: (p[0], p[1]))
    return [a for _, _, a in pairs]
```

### `contours_ownership/depth.py:116-197` — def `spatial_clustering`

```python
def spatial_clustering(
    dets: List[Detection],
    anchor_positions: Optional[Dict[Any, Tuple[float, ...]]],
    radius: float,
    unpositioned: str = "drop",
) -> List[List[Detection]]:
    """Connected components by spatial proximity.

    A detection whose anchor has no position cannot be placed in any
    component.  ``unpositioned="drop"`` (the historical behaviour) omits it
    from the output; ``"singleton"`` returns it as its own one-member
    component so the caller can see it was not clustered.  Either way the
    choice is now explicit instead of an unlogged ``continue``.
    """
    if unpositioned not in ("drop", "singleton"):
        raise ValueError("unpositioned must be 'drop' or 'singleton'")
    if not dets:
        return []
    if not anchor_positions:
        # [U30 D6] An empty position table cannot place ANY detection:
        # "singleton" yields one one-member component per detection;
        # "drop" yields nothing.  Never fall back to "all dets as one
        # component" — that binds mutually unplaceable detections.
        if unpositioned == "singleton":
            return [[d] for d in dets]
        return []
    # [C1] uniform-grid neighbour search (exact-value-preserving): a
    # detection within `radius` of a query point lies in the query
    # point's cell or an adjacent one (cell = radius).  Component
    # MEMBERSHIP is identical to the full scan; the member ORDER is
    # re-sorted to the original `dets` order before returning, so the
    # output lists are byte-identical to the full-scan version.
    components: List[List[Detection]] = []
    assigned: Set[Detection] = set()
    _grid: Dict[Tuple[int, int], List[Detection]] = {}
    if radius > 0.0:
        for d in dets:
            _p = anchor_positions.get(d.alpha)
            if _p is None or len(_p) < 2:
                continue
            _grid.setdefault(
                (int(math.floor(_p[0] / radius)),
                 int(math.floor(_p[1] / radius))), []).append(d)
    _order = {id(d): k for k, d in enumerate(dets)}
    for d in dets:
        if d in assigned:
            continue
        pos = anchor_positions.get(d.alpha)
        if pos is None or len(pos) < 2:
            if unpositioned == "singleton":
                assigned.add(d)
                components.append([d])
            continue
        comp = [d]
        assigned.add(d)
        stack = [d]
        while stack:
            curr = stack.pop()
            p_curr = anchor_positions.get(curr.alpha)
            if p_curr is None or len(p_curr) < 2:
                continue
            if radius > 0.0:
                _gx, _gy = (int(math.floor(p_curr[0] / radius)),
                            int(math.floor(p_curr[1] / radius)))
                _near = [o for _cx in range(_gx - 1, _gx + 2)
                         for _cy in range(_gy - 1, _gy + 2)
                         for o in _grid.get((_cx, _cy), ())]
            else:
                _near = dets
            for other in _near:
                if other in assigned:
                    continue
                p_other = anchor_positions.get(other.alpha)
                if p_other is None or len(p_other) < 2:
                    continue
                if math.hypot(p_curr[0] - p_other[0], p_curr[1] - p_other[1]) <= radius:
                    comp.append(other)
                    assigned.add(other)
                    stack.append(other)
        comp.sort(key=lambda z: _order[id(z)])
        components.append(comp)
    return components
```

### `contours_ownership/fragment_ownership.py:670-861` — def `fragment_ownership_records`

```python
def fragment_ownership_records(
    chain_dets: Sequence[Any],
    anchor_positions: Optional[Dict[Any, Any]],
    observation: Any = None,
    extraction_scale: float = 0.0,
    t_junction_positions: Optional[Sequence[Any]] = None,
) -> List[Dict[str, Any]]:
    """One ownership record per chain member (an oriented edge fragment).

    Record keys: alpha (the fragment's CONTOUR_PEAK anchor), partner (same-figure
    fragment anchor or None), neighbor (occlusion fragment anchor or None),
    signed ([-1, 1]; + = owner on the LEFT of travel), curvature ([-1, 1]),
    arc (member position as a fraction of the chain), strength (|signed|),
    vertex (member index).

    Geometry is carried as non-identity data so a consumer does not have to
    re-derive a second source of truth from the anchors:

    * ``pos`` -- image position (x, y) of the member peak.
    * ``normal`` -- unit LEFT normal of the travel direction, i.e. the side
      the owner is on when ``signed > 0``.
    * ``turn`` -- signed discrete turn in TRAVEL order, normalised by pi/2
      into [-1, 1].  Owner-relative curvature is ``turn * sign(signed)``.
    * ``chain``, ``n_chain``, ``closed`` -- chain membership and closure.

    These keys are derived from the same travel walk as ``signed``; adding
    them changes no existing value.
    """
    if not chain_dets or not anchor_positions:
        return []

    lum = _luminance(observation)
    interior = None
    try:
        from enclosure.interior_field import interior_field_for
        interior = interior_field_for(observation, luminance=lum)
        _note_enclosure_import(True)
    except Exception:
        # [A3] warn-once + recorded flag instead of silent swallow.
        _note_enclosure_import(False)
        interior = None
    median_wl = _median_wavelength(observation)
    if median_wl is None or median_wl <= 0.0:
        base = float(extraction_scale) if extraction_scale > 0.0 else 1.0
        median_wl = base * 0.5
    offset = float(PERPENDICULAR_SCALE) * float(median_wl)
    tjs = _t_junctions(observation, t_junction_positions)
    junction_radius = float(P.BO_PARTNER_RADIUS_SCALE) * offset
    weights = _weights()

    fragments: List[Dict[str, Any]] = []
    for det in sorted(chain_dets, key=_detection_sort_key):
        anchors, positions, _idxs, closed = _travel_members(det, anchor_positions)
        n = len(positions)
        if n < 2:
            continue
        frames = _frame(positions, closed)
        s_local: List[float] = []
        lo_local: List[float] = []
        enc_local: List[float] = []
        for i in range(n):
            fr = frames[i]
            if fr is None:
                s_local.append(0.0)
                lo_local.append(0.0)
                enc_local.append(0.0)
                continue
            nx, ny, curv = fr
            enc_i = _enclosure_cue(interior, positions[i], (nx, ny))
            cues = {
                "convexity": curv,
                "enclosure": enc_i,
                "t_junction": _t_junction_cue(positions[i], (nx, ny), tjs,
                                              junction_radius),
            }
            s_local.append(combine_ownership_logodds(cues, weights))
            lo_local.append(ownership_logodds(cues, weights))
            enc_local.append(float(enc_i) if enc_i is not None else 0.0)
        s_final = _consensus(s_local, frames, closed, positions, tjs,
                             junction_radius)
        # The RAW log-odds get the same consensus smoothing.  They are carried
        # alongside `signed` (which stays the tanh value, so nothing that reads
        # it changes) and are what the calibrated probability is fitted on.
        lo_final = _consensus(lo_local, frames, closed, positions, tjs,
                              junction_radius)
        cal = _calibration()
        chain_key = serialize_value(det.alpha)
        # [B6a] the arc position is ARC-LENGTH normalised (cumulative
        # chord length from the chain start to this vertex, over the
        # chain's total length; a closed ring includes the wrap segment),
        # not the member index fraction -- unevenly spaced peaks of one
        # contour must sit at their geometric positions along it.  Falls
        # back to the index fraction when the chain has no measurable
        # length.
        _segs = [math.hypot(float(positions[k + 1][0]) - float(positions[k][0]),
                            float(positions[k + 1][1]) - float(positions[k][1]))
                 for k in range(n - 1)]
        if closed and n >= 3:
            _segs.append(math.hypot(float(positions[0][0]) - float(positions[-1][0]),
                                    float(positions[0][1]) - float(positions[-1][1])))
        _arc_total = sum(_segs)
        if _arc_total > 0.0 and math.isfinite(_arc_total):
            arc_fracs: List[float] = []
            _cum = 0.0
            for _ai in range(n):
                arc_fracs.append(_cum / _arc_total)
                if _ai < len(_segs):
                    _cum += _segs[_ai]
        else:
            arc_fracs = [(_ai + 0.5) / n for _ai in range(n)]
        for i in range(n):
            fr = frames[i]
            if fr is None:
                continue
            fragments.append(dict(
                alpha=anchors[i],
                pos=positions[i],
                normal=(fr[0], fr[1]),
                curv=fr[2],
                signed=s_final[i],
                logodds=float(lo_final[i]),
                logodds_local=float(lo_local[i]),
                enclosure=float(enc_local[i]),
                # Calibrated on ENCLOSURE, not on the log-odds: Session G
                # measured the raw log-odds magnitude to carry no information
                # about correctness (AUC 0.43-0.53), while |enclosure| carries
                # 0.65 on held-out scenes and separates a silhouette from an
                # occlusion boundary at AUC 0.9997.
                owner_prob=ownership_probability(float(enc_local[i]),
                                                 slope=cal["slope"],
                                                 intercept=cal["intercept"]),
                chain=chain_key,
                index=i,
                n_chain=n,
                closed=closed,
                offset=offset,
                arc=float(arc_fracs[i]),
            ))

    _pair_edges(fragments)

    records: List[Dict[str, Any]] = []
    for f in fragments:
        n = max(1, f["n_chain"])
        # [A2] non-finite record values abstain to the neutral 0.0
        # instead of clamping to +1.0 (a fabricated strong vote).
        signed = _clamp_signed(f["signed"])
        # [B6b] HONEST turn_angle: `curv` is the normalised TURN ANGLE
        # from _frame (turn / (pi/2) into [-1, 1]), not a Menger
        # curvature, and the record now names it so.  `turn` remains as
        # its legacy alias key; `curvature` -- the key the BORDER_
        # OWNERSHIP slot reads -- carries the OWNER-RELATIVE bend
        # turn * sign(signed), so the slot's sign is measured from the
        # owner's side.  A chain where NO vertex measured a turn (a
        # 2-member OPEN chain: no vertex has two neighbours) ABSTAINS
        # with None rather than a fabricated 0.0 -- and CHAIN_MIN_
        # POLYLINE is not raised to hide the case.
        _turn_angle = _clamp_signed(f["curv"])
        if not f["closed"] and int(f["n_chain"]) < 3:
            _turn_angle = None
            _curvature = None
        elif signed == 0.0:
            # [FIX-2] no owner side -> owner-relative curvature is
            # UNDEFINED: multiplying turn by 0.0 reported a sharp 90deg
            # corner as curvature 0.0 ("straight").  Abstain (None ->
            # ABSENT in the v2 writer); turn_angle stays measured.
            _curvature = None
        else:
            _sgn = 1.0 if signed > 0.0 else -1.0
            _curvature = _clamp_signed(_turn_angle * _sgn)
        records.append(dict(
            alpha=f["alpha"],
            partner=f["partner"],
            neighbor=f["neighbor"],
            signed=signed,
            curvature=_curvature,
            arc=float(f.get("arc", (f["index"] + 0.5) / n)),
            strength=abs(signed),
            vertex=int(f["index"]),
            pos=(float(f["pos"][0]), float(f["pos"][1])),
            normal=(float(f["normal"][0]), float(f["normal"][1])),
            turn=_turn_angle,
            turn_angle=_turn_angle,
            chain=f["chain"],
            n_chain=n,
            closed=bool(f["closed"]),
            logodds=float(f["logodds"]),
            logodds_local=float(f["logodds_local"]),
            enclosure=float(f["enclosure"]),
            owner_prob=float(f["owner_prob"]),
        ))
    return records
```

### `contours_ownership/ownership.py:67-75` — def `ownership_signed`

```python
def ownership_signed(det: Any) -> float:
    """The signed figure-ground value of a BorderOwnership detection, in
    [-1, 1]: +1 = the entity (`alpha`) is the figure, -1 = the neighbour is.
    Decoded as the bin CENTRE of the `_q_signed(..., 8)` slot, matching the
    producer and `_bo_depth_constraints`."""
    q = _quantized(det)
    if len(q) < 2:
        return 0.0
    return (float(q[1]) + 0.5) / BO_BINS * 2.0 - 1.0
```

### `contracts/_text.py:561-561` — const `B18_NOISE_FLOOR`

```python
B18_NOISE_FLOOR: float = 0.01
```

### `contracts/_text.py:563-563` — const `B18_SIGMA0`

```python
B18_SIGMA0: float = 0.02         # semisaturation floor
```

### `contracts/_text.py:571-571` — const `B18_SURROUND_RATIO`

```python
B18_SURROUND_RATIO: float = 3.0
```

### `contracts/_text.py:565-565` — const `B18_W_CENTER`

```python
B18_W_CENTER: float = 1.0        # weight of the (theta, sf) cross-channel pool
```

### `contracts/_text.py:567-567` — const `B18_W_SURROUND`

```python
B18_W_SURROUND: float = 1.0      # weight of the spatial surround
```

### `contracts/_text.py:349-349` — const `B1_HIST_CLAMP`

```python
B1_HIST_CLAMP = 0.2
```

### `contracts/_text.py:367-367` — const `B1_NORM_SIGMA`

```python
B1_NORM_SIGMA: float = 0.05
```

### `contracts/_text.py:369-369` — const `B1_NORM_SIGMA_THETA`

```python
B1_NORM_SIGMA_THETA: float = 1.2
```

### `contracts/_text.py:363-363` — const `B1_PHASE_ACROSS_SIGMA`

```python
B1_PHASE_ACROSS_SIGMA: float = 2.0
```

### `contracts/_text.py:353-353` — const `B1_PHASE_R_MIN`

```python
B1_PHASE_R_MIN = 0.1
```

### `contracts/_text.py:555-555` — const `B2_COS_SIGMA_SF`

```python
B2_COS_SIGMA_SF: float = 0.8
```

### `contracts/_text.py:283-283` — const `BETA_F_CHANNEL`

```python
BETA_F_CHANNEL = 0.95
```

### `contracts/_text.py:374-374` — const `BINDER_COMPLETE_POSITION_MAP`

```python
BINDER_COMPLETE_POSITION_MAP = True
```

### `contracts/_text.py:197-197` — const `BO_COLOR_WEIGHT`

```python
BO_COLOR_WEIGHT: float = 0.2
```

### `contracts/_text.py:201-201` — const `BO_CUE_SCALE`

```python
BO_CUE_SCALE: float = 2.0
```

### `contracts/_text.py:193-193` — const `BO_CURVATURE_WEIGHT`

```python
BO_CURVATURE_WEIGHT: float = 0.4
```

### `contracts/_text.py:205-205` — const `BO_FRAGMENT_OWNERSHIP_ENABLED`

```python
BO_FRAGMENT_OWNERSHIP_ENABLED: bool = True
```

### `contracts/_text.py:203-203` — const `BO_GRAVITY_SCALE`

```python
BO_GRAVITY_SCALE: float = 10.0
```

### `contracts/_text.py:199-199` — const `BO_GRAVITY_WEIGHT`

```python
BO_GRAVITY_WEIGHT: float = 0.1
```

### `contracts/_text.py:191-191` — const `BO_RICHNESS_FALLBACK`

```python
BO_RICHNESS_FALLBACK: float = 0.0
```

### `contracts/_text.py:189-189` — const `BO_TEXTURE_BIN_MAX`

```python
BO_TEXTURE_BIN_MAX: float = 9.0
```

### `contracts/_text.py:195-195` — const `BO_TEXTURE_WEIGHT`

```python
BO_TEXTURE_WEIGHT: float = 0.3
```

### `contracts/_text.py:710-710` — const `CHAIN_ANCHOR_OFFSET`

```python
CHAIN_ANCHOR_OFFSET: int = 100_000
```

### `contracts/_text.py:433-433` — const `CHROMATIC_ORIENTED_BANK`

```python
CHROMATIC_ORIENTED_BANK = True
```

### `contracts/_text.py:624-624` — const `COLOR_ACHROMATIC_EPS`

```python
COLOR_ACHROMATIC_EPS: float = 0.02
```

### `contracts/_text.py:604-604` — const `COLOR_BY_BINS`

```python
COLOR_BY_BINS: int = 12
```

### `contracts/_text.py:618-618` — const `COLOR_BY_WEIGHT`

```python
COLOR_BY_WEIGHT: float = 1.8
```

### `contracts/_text.py:418-418` — const `COLOR_CONTRAST_RADIUS`

```python
COLOR_CONTRAST_RADIUS = 3
```

### `contracts/_text.py:608-608` — const `COLOR_HUE_BINS`

```python
COLOR_HUE_BINS: int = 16  # Circular -> range 8.0
```

### `contracts/_text.py:622-622` — const `COLOR_ILLUM_FRAC`

```python
COLOR_ILLUM_FRAC: float = 0.25
```

### `contracts/_text.py:614-614` — const `COLOR_LOG_OPPONENT_ALPHA_LM`

```python
COLOR_LOG_OPPONENT_ALPHA_LM: float = 1.5
```

### `contracts/_text.py:616-616` — const `COLOR_LOG_OPPONENT_ALPHA_S`

```python
COLOR_LOG_OPPONENT_ALPHA_S: float = 2.5 * 1.8  # = 4.5
```

### `contracts/_text.py:600-600` — const `COLOR_LUM_BINS`

```python
COLOR_LUM_BINS: int = 8
```

### `contracts/_text.py:612-612` — const `COLOR_RETINEX_SIGMA_COARSE_RATIO`

```python
COLOR_RETINEX_SIGMA_COARSE_RATIO: float = 4.0 # S channels (coarse detail)
```

### `contracts/_text.py:610-610` — const `COLOR_RETINEX_SIGMA_FINE_RATIO`

```python
COLOR_RETINEX_SIGMA_FINE_RATIO: float = 1.0   # L/M channels (fine detail)
```

### `contracts/_text.py:602-602` — const `COLOR_RG_BINS`

```python
COLOR_RG_BINS: int = 16
```

### `contracts/_text.py:606-606` — const `COLOR_SAT_BINS`

```python
COLOR_SAT_BINS: int = 8
```

### `contracts/_text.py:620-620` — const `COLOR_SAT_SCALE`

```python
COLOR_SAT_SCALE: float = 3.0
```

### `contracts/_text.py:475-475` — const `CONTENT_CELL_ENERGY_FLOOR`

```python
CONTENT_CELL_ENERGY_FLOOR: float = 0.01
```

### `contracts/_text.py:469-469` — const `CONTENT_CELL_ENERGY_FRAC`

```python
CONTENT_CELL_ENERGY_FRAC: float = 0.30
```

### `contracts/_text.py:480-480` — const `CONTENT_KEYPOINT_SEP_PX`

```python
CONTENT_KEYPOINT_SEP_PX: float = 8.0
```

### `contracts/_text.py:482-482` — const `CONTENT_NODE_MAX_PER_KIND`

```python
CONTENT_NODE_MAX_PER_KIND: int = 120
```

### `contracts/_text.py:465-465` — const `CONTENT_WINDOW_ENERGY_FRAC`

```python
CONTENT_WINDOW_ENERGY_FRAC: float = 0.5
```

### `contracts/_text.py:467-467` — const `CONTENT_WINDOW_MAX_PX`

```python
CONTENT_WINDOW_MAX_PX: float = 48.0
```

### `contracts/_text.py:183-183` — const `CONTOUR_CORNER_TURN_FRAC`

```python
CONTOUR_CORNER_TURN_FRAC: float = 0.25      # corner if |turn| > 0.25 * pi
```

### `contracts/_text.py:83-83` — const `CONTOUR_FRAGMENT_KAPPA_CAP`

```python
CONTOUR_FRAGMENT_KAPPA_CAP = 8.0
```

### `contracts/_text.py:81-81` — const `CONTOUR_FRAGMENT_LEN_FRAC`

```python
CONTOUR_FRAGMENT_LEN_FRAC = 0.35
```

### `contracts/_text.py:187-187` — const `CONTOUR_GEOM_BAND_BINS`

```python
CONTOUR_GEOM_BAND_BINS: int = 3             # corners within this many bins of 90 deg use geometry
```

### `contracts/_text.py:179-179` — const `CONTOUR_N_SEQ`

```python
CONTOUR_N_SEQ: int = 20
```

### `contracts/_text.py:181-181` — const `CONTOUR_SEQ_LEVELS`

```python
CONTOUR_SEQ_LEVELS: int = 9                 # odd: zero sits on the centre level
```

### `contracts/_text.py:185-185` — const `CONTOUR_TOTAL_TURN_MAX`

```python
CONTOUR_TOTAL_TURN_MAX: float = 8.0 * math.pi
```

### `contracts/_text.py:714-714` — const `CORNER_ANCHOR_OFFSET`

```python
CORNER_ANCHOR_OFFSET: int = 200_000
```

### `contracts/_text.py:720-720` — const `CORNER_MIN_TURN`

```python
CORNER_MIN_TURN: float = 0.60
```

### `contracts/_text.py:628-628` — const `CURVE_COMPLEX_TEMPLATE_BINS`

```python
CURVE_COMPLEX_TEMPLATE_BINS: int = 8
```

### `contracts/_text.py:273-273` — const `DELTA_CHANNEL_HYST`

```python
DELTA_CHANNEL_HYST = 0.02
```

### `contracts/_text.py:308-308` — const `DENSE_NORMALISER`

```python
DENSE_NORMALISER: str = "local"
```

### `contracts/_text.py:416-416` — const `DIVISIVE_ANISO_POOL_RADIUS`

```python
DIVISIVE_ANISO_POOL_RADIUS = 16.0   # px; NOT DIVISIVE_POOL_RADIUS
```

### `contracts/_text.py:400-400` — const `DIVISIVE_POOL_SIGMA`

```python
DIVISIVE_POOL_SIGMA = 2.0
```

### `contracts/_text.py:396-396` — const `DIVISIVE_SIGMA`

```python
DIVISIVE_SIGMA = 0.1
```

### `contracts/_text.py:414-414` — const `DIVISIVE_SIGMA_SF`

```python
DIVISIVE_SIGMA_SF = 0.8             # log2 spatial-frequency width
```

### `contracts/_text.py:410-410` — const `DIVISIVE_SIGMA_THETA`

```python
DIVISIVE_SIGMA_THETA = 1.2          # orientation pooling width, radians
```

### `contracts/_text.py:404-404` — const `DIVISIVE_W_CROSS`

```python
DIVISIVE_W_CROSS = 0.3
```

### `contracts/_text.py:402-402` — const `DIVISIVE_W_SPATIAL`

```python
DIVISIVE_W_SPATIAL = 0.7
```

### `contracts/_text.py:577-577` — const `ENDSTOP_DOUBLE_RATIO`

```python
ENDSTOP_DOUBLE_RATIO: float = 0.6
```

### `contracts/_text.py:575-575` — const `ENDSTOP_ENERGY_FRAC`

```python
ENDSTOP_ENERGY_FRAC: float = 0.25
```

### `contracts/_text.py:579-579` — const `ENDSTOP_EPS`

```python
ENDSTOP_EPS: float = 1e-6
```

### `contracts/_text.py:573-573` — const `ENDSTOP_FLANK_KAPPA`

```python
ENDSTOP_FLANK_KAPPA: float = 1.5
```

### `contracts/_text.py:581-581` — const `ENDSTOP_NMS_MULT`

```python
ENDSTOP_NMS_MULT: float = 2.0
```

### `contracts/_text.py:583-583` — const `ENDSTOP_RIM_FRAC`

```python
ENDSTOP_RIM_FRAC: float = 1.0
```

### `contracts/_text.py:9-9` — const `EPSILON`

```python
EPSILON = 1e-9
```

### `contracts/_text.py:279-279` — const `ETA_CTX_CHANNEL`

```python
ETA_CTX_CHANNEL = 0.05
```

### `contracts/_text.py:281-281` — const `ETA_FAT_CHANNEL`

```python
ETA_FAT_CHANNEL = 0.05
```

### `contracts/_text.py:140-140` — const `FE_KEYPOINTS`

```python
FE_KEYPOINTS: bool = os.environ.get("FE_KEYPOINTS", "0") != "0"
```

### `contracts/_text.py:142-142` — const `FE_PLACE_LAYER`

```python
FE_PLACE_LAYER: bool = os.environ.get("FE_PLACE_LAYER", "0") != "0"
```

### `contracts/_text.py:737-737` — const `FE_SOFT_CHANNEL_GATE`

```python
FE_SOFT_CHANNEL_GATE: bool = True
```

### `contracts/_text.py:747-747` — const `FE_SOFT_GATE_BAND`

```python
FE_SOFT_GATE_BAND: float = 0.10
```

### `contracts/_text.py:758-758` — const `FE_SOFT_GATE_CENTRE_SHIFT`

```python
FE_SOFT_GATE_CENTRE_SHIFT: float = 0.0
```

### `contracts/_text.py:751-751` — const `FE_SOFT_GATE_NOISE_FLOOR`

```python
FE_SOFT_GATE_NOISE_FLOOR: float = 0.05
```

### `contracts/_text.py:742-742` — const `FE_SOFT_GATE_PERCENTILE`

```python
FE_SOFT_GATE_PERCENTILE: float = 0.95
```

### `contracts/_text.py:137-138` — const `FE_SUBPIXEL_GABOR_ANCHOR`

```python
FE_SUBPIXEL_GABOR_ANCHOR: bool = os.environ.get(
    "FE_SUBPIXEL_GABOR_ANCHOR", "0") != "0"
```

### `contracts/_text.py:727-727` — const `FE_SUBPIXEL_PEAK_POS`

```python
FE_SUBPIXEL_PEAK_POS: bool = False
```

### `contracts/_text.py:371-371` — const `FFT_KERNEL_THRESHOLD`

```python
FFT_KERNEL_THRESHOLD = 31
```

### `contracts/_text.py:661-661` — const `FRONT_END_REF_DIAGONAL_PX`

```python
FRONT_END_REF_DIAGONAL_PX: float = 362.0386719678744  # sqrt(256^2 + 256^2)
```

### `contracts/_text.py:335-335` — const `GABOR_ASPECT`

```python
GABOR_ASPECT = 0.5
```

### `contracts/_text.py:355-355` — const `GABOR_COMPLEX_POOL_RF_FRAC`

```python
GABOR_COMPLEX_POOL_RF_FRAC: float = 0.3
```

### `contracts/_text.py:359-359` — const `GABOR_COMPLEX_POOL_SIGMA_THETA`

```python
GABOR_COMPLEX_POOL_SIGMA_THETA: float = 0.0
```

### `contracts/_text.py:337-337` — const `GABOR_KERNEL_MAX`

```python
GABOR_KERNEL_MAX = 113
```

### `contracts/_text.py:339-341` — const `GABOR_KERNEL_SIZE_FROM_MAX_SIGMA`

```python
GABOR_KERNEL_SIZE_FROM_MAX_SIGMA: bool = (
    os.environ.get("GABOR_KERNEL_SIZE_FROM_MAX_SIGMA", "1") == "1"
)
```

### `contracts/_text.py:323-323` — const `GABOR_N_SF`

```python
GABOR_N_SF = 5
```

### `contracts/_text.py:321-321` — const `GABOR_N_THETA`

```python
GABOR_N_THETA = 12
```

### `contracts/_text.py:331-331` — const `GABOR_SF_MAX`

```python
GABOR_SF_MAX = 0.35
```

### `contracts/_text.py:329-329` — const `GABOR_SF_MIN`

```python
GABOR_SF_MIN = 0.06
```

### `contracts/_text.py:333-333` — const `GABOR_SIGMA_X_FRAC`

```python
GABOR_SIGMA_X_FRAC = 0.56
```

### `contracts/_text.py:769-769` — const `GREY_FORM`

```python
GREY_FORM: str = os.environ.get("GREY_FORM", "linear")
```

### `contracts/_text.py:121-121` — const `HIGHER_LENS_ENABLED`

```python
HIGHER_LENS_ENABLED: bool = True
```

### `contracts/_text.py:420-420` — const `ILLUMINANT_TOP_FRAC`

```python
ILLUMINANT_TOP_FRAC = 0.1
```

### `contracts/_text.py:652-652` — const `ILLUSORY_ANGLE_TOL_RAD`

```python
ILLUSORY_ANGLE_TOL_RAD: float = math.pi / 12.0
```

### `contracts/_text.py:654-654` — const `ILLUSORY_MAX_CANDIDATES`

```python
ILLUSORY_MAX_CANDIDATES: int = 1000
```

### `contracts/_text.py:507-507` — const `INTERIOR_PROBE_PX`

```python
INTERIOR_PROBE_PX: float = 3.0
```

### `contracts/_text.py:523-523` — const `JUNCTION_ARM_CLUSTER_TOL`

```python
JUNCTION_ARM_CLUSTER_TOL: float = math.pi / 36.0
```

### `contracts/_text.py:592-592` — const `JUNCTION_COLLINEAR_TOL`

```python
JUNCTION_COLLINEAR_TOL: float = math.pi / 6.0  # radians (30 deg) for T/X collinearity
```

### `contracts/_text.py:126-127` — const `JUNCTION_FAMILY_SPLIT`

```python
JUNCTION_FAMILY_SPLIT: bool = os.environ.get(
    "JUNCTION_FAMILY_SPLIT", "1") != "0"
```

### `contracts/_text.py:596-596` — const `JUNCTION_SATURATION_ARMS`

```python
JUNCTION_SATURATION_ARMS: int = 4              # Arm count where z saturates to 1.0
```

### `contracts/_text.py:594-594` — const `JUNCTION_STAR_TOL`

```python
JUNCTION_STAR_TOL: float = math.pi / 12.0      # radians (15 deg) base tolerance for Star uniformity
```

### `contracts/_text.py:275-275` — const `KAPPA_CHANNEL_THETA`

```python
KAPPA_CHANNEL_THETA = 0.05
```

### `contracts/_text.py:164-164` — const `KAPPA_CONTOUR_CONTINUITY`

```python
KAPPA_CONTOUR_CONTINUITY = 2.0
```

### `contracts/_text.py:285-285` — const `KAPPA_C_CHANNEL`

```python
KAPPA_C_CHANNEL = 0.05
```

### `contracts/_text.py:650-650` — const `KAPPA_ILLUSORY_MAX_GAP`

```python
KAPPA_ILLUSORY_MAX_GAP: float = 6.0
```

### `contracts/_text.py:598-598` — const `KAPPA_JUNCTION_RADIUS`

```python
KAPPA_JUNCTION_RADIUS: float = 2.0
```

### `contracts/_text.py:287-287` — const `KAPPA_R_CHANNEL`

```python
KAPPA_R_CHANNEL = 0.05
```

### `contracts/_text.py:162-162` — const `KAPPA_SURROUND_SUPPRESS`

```python
KAPPA_SURROUND_SUPPRESS = 1.5
```

### `contracts/_text.py:794-794` — const `KP_ANISOTROPY_RATIO`

```python
KP_ANISOTROPY_RATIO: bool = os.environ.get("KP_ANISOTROPY_RATIO", "1") != "0"
```

### `contracts/_text.py:783-784` — const `KP_GRADED_POPULATION`

```python
KP_GRADED_POPULATION: bool = os.environ.get(
    "KP_GRADED_POPULATION", "0") != "0"
```

### `contracts/_text.py:771-772` — const `KP_GRADED_SIMILARITY`

```python
KP_GRADED_SIMILARITY: bool = os.environ.get(
    "KP_GRADED_SIMILARITY", "0") != "0"
```

### `contracts/_text.py:774-774` — const `KP_GRADED_VARIANT`

```python
KP_GRADED_VARIANT: str = os.environ.get("KP_GRADED_VARIANT", "wide")
```

### `contracts/_text.py:796-796` — const `KP_NOISE_FLOOR_K`

```python
KP_NOISE_FLOOR_K: float = float(os.environ.get("KP_NOISE_FLOOR_K", "6.0"))
```

### `contracts/_text.py:804-804` — const `LENS_ANCHOR_RESOLUTION`

```python
LENS_ANCHOR_RESOLUTION: bool = os.environ.get("LENS_ANCHOR_RESOLUTION", "1") != "0"
```

### `contracts/_text.py:802-802` — const `LENS_AREA_FROM_SHAPE`

```python
LENS_AREA_FROM_SHAPE: bool = os.environ.get("LENS_AREA_FROM_SHAPE", "1") != "0"
```

### `contracts/_text.py:551-551` — const `LENS_POOL_NORMALIZE`

```python
LENS_POOL_NORMALIZE: bool = True
```

### `contracts/_text.py:553-553` — const `LENS_POOL_PRIOR_MASS`

```python
LENS_POOL_PRIOR_MASS: float = 1.0
```

### `contracts/_text.py:545-545` — const `LUM_ADAPT_A`

```python
LUM_ADAPT_A: float = 1.0
```

### `contracts/_text.py:542-542` — const `LUM_ADAPT_FRAC`

```python
LUM_ADAPT_FRAC: float = 0.15
```

### `contracts/_text.py:549-549` — const `LUM_ADAPT_L0`

```python
LUM_ADAPT_L0: float = 0.02
```

### `contracts/_text.py:327-327` — const `MAX_M_PREV_SIZE`

```python
MAX_M_PREV_SIZE: int = 50_000
```

### `contracts/_text.py:394-394` — const `MIN_PYRAMID_DIM`

```python
MIN_PYRAMID_DIM = 16
```

### `contracts/_text.py:424-424` — const `OBSERVATION_RETINEX_ON_SPARSE`

```python
OBSERVATION_RETINEX_ON_SPARSE = True
```

### `contracts/_text.py:157-158` — const `ORIENTATION_ANCHOR_FOLLOW_RF_RATIO`

```python
ORIENTATION_ANCHOR_FOLLOW_RF_RATIO: float = float(os.environ.get(
    "ORIENTATION_ANCHOR_FOLLOW_RF_RATIO", "0.5"))
```

### `contracts/_text.py:154-155` — const `ORIENTATION_ANCHOR_RF_FRAC`

```python
ORIENTATION_ANCHOR_RF_FRAC: float = float(os.environ.get(
    "ORIENTATION_ANCHOR_RF_FRAC", "1.5"))
```

### `contracts/_text.py:151-152` — const `ORIENTATION_ANCHOR_WINDOW_FRAC`

```python
ORIENTATION_ANCHOR_WINDOW_FRAC: float = float(os.environ.get(
    "ORIENTATION_ANCHOR_WINDOW_FRAC", "0.625"))
```

### `contracts/_text.py:106-106` — const `ORIENTATION_ANGLE_RELATION_KAPPA`

```python
ORIENTATION_ANGLE_RELATION_KAPPA = 1.0
```

### `contracts/_text.py:104-104` — const `ORIENTATION_ANGLE_RELATION_SIGMA_THETA`

```python
ORIENTATION_ANGLE_RELATION_SIGMA_THETA = math.pi / 12.0
```

### `contracts/_text.py:589-589` — const `ORIENTATION_C50`

```python
ORIENTATION_C50: float = 0.5
```

### `contracts/_text.py:587-587` — const `ORIENTATION_CONTRAST_BINS`

```python
ORIENTATION_CONTRAST_BINS: int = 8
```

### `contracts/_text.py:32-32` — const `ORIENTATION_ELONG_SKIP`

```python
ORIENTATION_ELONG_SKIP = 0.9
```

### `contracts/_text.py:35-35` — const `ORIENTATION_GRADIENT_MIN`

```python
ORIENTATION_GRADIENT_MIN = 0.035
```

### `contracts/_text.py:441-441` — const `ORIENTATION_MIN_RESPONSE`

```python
ORIENTATION_MIN_RESPONSE = 0.02
```

### `contracts/_text.py:439-439` — const `ORIENTATION_N_CONTRAST`

```python
ORIENTATION_N_CONTRAST = 16
```

### `contracts/_text.py:28-28` — const `ORIENTATION_N_ELONG`

```python
ORIENTATION_N_ELONG = 5
```

### `contracts/_text.py:25-25` — const `ORIENTATION_N_THETA`

```python
ORIENTATION_N_THETA = 24
```

### `contracts/_text.py:585-585` — const `ORIENTATION_PHASE_BINS`

```python
ORIENTATION_PHASE_BINS: int = 24
```

### `contracts/_text.py:134-135` — const `ORIENTATION_PIXEL_ANCHORS`

```python
ORIENTATION_PIXEL_ANCHORS: bool = os.environ.get(
    "ORIENTATION_PIXEL_ANCHORS", "1") != "0"
```

### `contracts/_text.py:325-325` — const `ORIENTATION_RICH_MARGINAL_BINS`

```python
ORIENTATION_RICH_MARGINAL_BINS: int = 60
```

### `contracts/_text.py:45-45` — const `ORIENTATION_SEGMENT_ARC_MAX`

```python
ORIENTATION_SEGMENT_ARC_MAX = 32.0
```

### `contracts/_text.py:41-41` — const `ORIENTATION_SEGMENT_MAX_PER_REGION`

```python
ORIENTATION_SEGMENT_MAX_PER_REGION = 8
```

### `contracts/_text.py:39-39` — const `ORIENTATION_SEGMENT_MIN_ARC`

```python
ORIENTATION_SEGMENT_MIN_ARC = 4.0
```

### `contracts/_text.py:49-49` — const `ORIENTATION_SEGMENT_MIN_POLYLINE`

```python
ORIENTATION_SEGMENT_MIN_POLYLINE = 12
```

### `contracts/_text.py:43-43` — const `ORIENTATION_SEGMENT_N_ARC`

```python
ORIENTATION_SEGMENT_N_ARC = 8
```

### `contracts/_text.py:47-47` — const `ORIENTATION_SEGMENT_N_POS`

```python
ORIENTATION_SEGMENT_N_POS = 8
```

### `contracts/_text.py:37-37` — const `ORIENTATION_SEGMENT_TARGET_N`

```python
ORIENTATION_SEGMENT_TARGET_N = 6
```

### `contracts/_text.py:132-132` — const `ORIENTATION_SPINE_EXTRA`

```python
ORIENTATION_SPINE_EXTRA: Tuple[Tuple[str, str], ...] = ()
```

### `contracts/_text.py:129-130` — const `ORIENTATION_SPINE_WIRED`

```python
ORIENTATION_SPINE_WIRED: bool = os.environ.get(
    "ORIENTATION_SPINE_WIRED", "1") != "0"
```

### `contracts/_text.py:705-705` — const `PEAK_ANCHOR_BASE`

```python
PEAK_ANCHOR_BASE: int = 1_000_000_000
```

### `contracts/_text.py:452-452` — const `POLARITY_ON_THRESHOLD`

```python
POLARITY_ON_THRESHOLD = 0.35
```

### `contracts/_text.py:23-23` — const `PRESENCE_EMA_BETA`

```python
PRESENCE_EMA_BETA = 0.9              # presence EMA decay (all lenses)
```

### `contracts/_text.py:392-392` — const `PYRAMID_N_LEVELS`

```python
PYRAMID_N_LEVELS = 4
```

### `contracts/_text.py:268-268` — const `Q_T`

```python
Q_T = 1.0  # Time quantization
```

### `contracts/_text.py:634-634` — const `REGION_SHAPE_AREA_BINS`

```python
REGION_SHAPE_AREA_BINS: int = 8
```

### `contracts/_text.py:636-636` — const `REGION_SHAPE_ASPECT_BINS`

```python
REGION_SHAPE_ASPECT_BINS: int = 8
```

### `contracts/_text.py:630-630` — const `REGION_SHAPE_CURV_BINS`

```python
REGION_SHAPE_CURV_BINS: int = 16
```

### `contracts/_text.py:632-632` — const `REGION_SHAPE_HIST_LEVELS`

```python
REGION_SHAPE_HIST_LEVELS: int = 8
```

### `contracts/_text.py:458-458` — const `RETINAL_CENTER_SIGMA`

```python
RETINAL_CENTER_SIGMA = 1.0
```

### `contracts/_text.py:460-460` — const `RETINAL_SURROUND_MULT`

```python
RETINAL_SURROUND_MULT = 3.0
```

### `contracts/_text.py:277-277` — const `RHO_CHANNEL_TARGET`

```python
RHO_CHANNEL_TARGET = 0.2
```

### `contracts/_text.py:525-525` — const `SETTLE_MAX_ITERS`

```python
SETTLE_MAX_ITERS = 6
```

### `contracts/_text.py:527-527` — const `SETTLE_STABILITY_EPS`

```python
SETTLE_STABILITY_EPS = 0.02
```

### `contracts/_text.py:443-443` — const `SIMPLE_CELL_GAIN`

```python
SIMPLE_CELL_GAIN = 0.8
```

### `contracts/_text.py:445-445` — const `SIMPLE_PHASE_SNR_MIN`

```python
SIMPLE_PHASE_SNR_MIN = 0.4
```

### `contracts/_text.py:447-447` — const `SIMPLE_SNR_FLOOR`

```python
SIMPLE_SNR_FLOOR = 0.1
```

### `contracts/_text.py:530-530` — const `SPATIAL_CELL_MIN`

```python
SPATIAL_CELL_MIN = 4.0
```

### `contracts/_text.py:123-124` — const `SPINE_IDENTITY_UNIFIED`

```python
SPINE_IDENTITY_UNIFIED: bool = os.environ.get(
    "SPINE_IDENTITY_UNIFIED", "1") != "0"
```

### `contracts/_text.py:648-648` — const `SYM_AXIS_UNDEFINED_BIN`

```python
SYM_AXIS_UNDEFINED_BIN: int = 12
```

### `contracts/_text.py:644-644` — const `SYM_FOLD_THRESHOLD`

```python
SYM_FOLD_THRESHOLD: float = 0.80
```

### `contracts/_text.py:646-646` — const `SYM_ISOTROPIC_SPREAD`

```python
SYM_ISOTROPIC_SPREAD: float = 0.05
```

### `contracts/_text.py:640-640` — const `SYM_N_AXES`

```python
SYM_N_AXES: int = 12
```

### `contracts/_text.py:638-638` — const `SYM_RESAMPLE_N`

```python
SYM_RESAMPLE_N: int = 48
```

### `contracts/_text.py:642-642` — const `SYM_TAU`

```python
SYM_TAU: float = 0.20
```

### `contracts/_text.py:436-436` — const `TEXTURE_BOUNDARY_GABOR`

```python
TEXTURE_BOUNDARY_GABOR: bool = True
```

### `contracts/_text.py:463-463` — const `TEXTURE_MIN_WINDOW`

```python
TEXTURE_MIN_WINDOW = 8
```

### `contracts/_text.py:14-14` — const `THETA_ACT_FLOOR`

```python
THETA_ACT_FLOOR = 0.05
```

### `contracts/_text.py:12-12` — const `THETA_ACT_MAX`

```python
THETA_ACT_MAX = 0.9
```

### `contracts/_text.py:271-271` — const `THETA_CHANNEL_BASE_INIT`

```python
THETA_CHANNEL_BASE_INIT = 0.15  # Lowered from 0.5. §2.7 thresholds must
```

### `contracts/_text.py:291-291` — const `THETA_CHANNEL_MAX`

```python
THETA_CHANNEL_MAX = 0.9
```

### `contracts/_text.py:289-289` — const `THETA_CHANNEL_MIN`

```python
THETA_CHANNEL_MIN = 0.05        # Lowered from 0.1. A silent channel's
```

### `contracts/_text.py:171-171` — const `THETA_CONTOUR_EDGE`

```python
THETA_CONTOUR_EDGE: float = 0.15
```

### `contracts/_text.py:169-169` — const `THETA_SURROUND_SUPPRESS`

```python
THETA_SURROUND_SUPPRESS: float = 0.9
```

### `contracts/_text.py:310-310` — const `VIEWGRAPH_DROP_CLASSES`

```python
VIEWGRAPH_DROP_CLASSES: Tuple[str, ...] = ()
```

### `contracts/concept_graph.py:39-269` — class `ConceptGraph`

```python
class ConceptGraph:
    """Store image pattern nodes, first-written geometry, and Binder edges."""

    def __init__(self) -> None:
        self._pattern_node_id_by_key: dict[tuple[str, bytes], int] = {}
        self._pattern_node_key_by_id: dict[int, tuple[str, bytes]] = {}
        self._pattern_node_signature: dict[int, TypedSignature] = {}
        self._pattern_node_population_count: dict[int, int] = {}
        self._pattern_node_anchor: dict[int, Any] = {}
        self._pattern_node_position: dict[int, tuple[float, float]] = {}

        self.edges: dict[tuple[int, int, EdgeType], Edge] = {}
        self._outgoing: dict[int, set[tuple[int, EdgeType]]] = defaultdict(set)
        self._incoming: dict[int, set[tuple[int, EdgeType]]] = defaultdict(set)
        # Canonical adjacency order is independent of weights and parameters.
        self._topo_version = 0
        self._out_cache: dict[int, tuple[int, list[Edge]]] = {}
        self._in_cache: dict[int, tuple[int, list[Edge]]] = {}

    def get_or_create_pattern_node(
        self,
        lens_type: str,
        signature_hash: bytes,
        signature: TypedSignature | None = None,
    ) -> int:
        key = (lens_type, signature_hash)
        nid = self._pattern_node_id_by_key.get(key)
        if nid is not None:
            if signature is not None:
                self._accumulate_pattern_population(nid, signature)
            return nid
        nid = len(self._pattern_node_id_by_key)
        self._pattern_node_id_by_key[key] = nid
        self._pattern_node_key_by_id[nid] = key
        if signature is not None:
            self._pattern_node_signature[nid] = signature
        return nid

    def _accumulate_pattern_population(self, nid: int, signature: TypedSignature) -> None:
        """Fold one writer's graded population into the node's posterior.

        The node's BINS are first-write-wins (the identity); the population
        is the running mean over the writers, so a pattern that many
        observations agree on reads differently from one a single writer
        asserted. Deterministic and order-independent in the limit: the mean
        of the same set of writers is the same vector whatever order they
        arrive in.
        """
        prev = self._pattern_node_signature.get(nid)
        if prev is None:
            self._pattern_node_signature[nid] = signature
            self._pattern_node_population_count[nid] = 1
            return
        pop = getattr(signature, "population", None)
        if not pop:
            return
        axes = get_population_axes(getattr(prev, "class_", "") or "")
        if axes is None:
            return
        n_prev = float(self._pattern_node_population_count.get(nid, 1))
        merged = merge_populations(getattr(prev, "population", ()) or (),
                                   n_prev, pop, 1.0, axes)
        if not merged:
            return
        self._pattern_node_signature[nid] = replace(
            prev, population=merged)
        self._pattern_node_population_count[nid] = int(n_prev) + 1

    def get_pattern_node_signature(self, nid: int) -> tuple[str, bytes] | None:
        return self._pattern_node_key_by_id.get(nid)

    def get_pattern_node_full_signature(self, nid: int) -> TypedSignature | None:
        return self._pattern_node_signature.get(nid)

    def note_pattern_node_anchor(self, nid: int, anchor: Any) -> None:
        """Record the anchor that first wrote this node."""
        self._pattern_node_anchor.setdefault(nid, anchor)

    def pattern_node_anchor_map(self) -> dict[int, Any]:
        return dict(self._pattern_node_anchor)

    def note_pattern_node_position(self, nid: int, position: Any) -> None:
        """Keep the first available image position for the node."""
        if nid not in self._pattern_node_position and position is not None and len(position) >= 2:
            self._pattern_node_position[nid] = (float(position[0]), float(position[1]))

    def pattern_node_position_map(self) -> dict[int, tuple[float, float]]:
        return dict(self._pattern_node_position)

    def pattern_node_position(self, nid: int) -> tuple[float, float] | None:
        return self._pattern_node_position.get(nid)

    def upsert_edge(
        self,
        src: int,
        dst: int,
        edge_type: EdgeType,
        signal: float,
        t: int,
        params: EdgeParams | EdgeParamsMixture | None = None,
    ) -> None:
        """Binder write path. Records the raw signal for this step; the
        weight EMA is applied by step_28_update_edges.

        Self-loop guard (§3.4): only SELF_BINDER_TYPES may have src == dst.
        """
        if src == dst and edge_type not in SELF_BINDER_TYPES:
            return
        key = (src, dst, edge_type)
        edge = self.edges.get(key)
        if edge is None:
            self.edges[key] = Edge(
                parent=src,
                child=dst,
                weight=0.0,
                edge_type=edge_type,
                pending_signal=signal,
                observed_at=t,
                initialized=False,
                params=params,
            )
            self._outgoing[src].add((dst, edge_type))
            self._incoming[dst].add((src, edge_type))
            self._topo_version += 1
        else:
            prev_t = edge.observed_at  # Capture previous observation step before update
            if edge.observed_at == t:
                edge.pending_signal = max(edge.pending_signal, signal)
            else:
                edge.pending_signal = signal
            edge.observed_at = t

            # [S3] Accumulate multimodal parameter distributions decaying strictly by time
            if params is not None:
                cur = edge.params
                if cur is None:
                    edge.params = params
                elif isinstance(cur, EdgeParamsMixture):
                    if isinstance(params, EdgeParamsMixture):
                        for p, m in zip(params.protos, params.mass):
                            cur.observe(p, t, weight=m * signal)
                    else:
                        cur.observe(params, t, weight=signal)
                elif isinstance(cur, EdgeParams):
                    mix = EdgeParamsMixture.from_point(cur, prev_t)
                    if isinstance(params, EdgeParamsMixture):
                        for p, m in zip(params.protos, params.mass):
                            mix.observe(p, t, weight=m * signal)
                    else:
                        mix.observe(params, t, weight=signal)
                    edge.params = mix

    def get_outgoing_edges(
        self, src: int, edge_type: EdgeType | None = None
    ) -> list[Edge]:
        cached = self._out_cache.get(src)
        if cached is None or cached[0] != self._topo_version:
            out = []
            for dst, et in self._outgoing.get(src, set()):
                e = self.edges.get((src, dst, et))
                if e is not None:
                    out.append(e)
            # [DETERMINISM §9] canonical order (see _topo_version note):
            # EdgeType hashes by Enum _name_ (a str), so raw set iteration
            # is PYTHONHASHSEED-randomized; every consumer must see ONE
            # order. Cached; rebuilt only on topology change.
            out.sort(key=lambda e: (e.child, e.edge_type.value))
            self._out_cache[src] = (self._topo_version, out)
        else:
            out = cached[1]
        if edge_type is None:
            return list(out)
        return [e for e in out if e.edge_type == edge_type]

    def get_incoming_edges(
        self, dst: int, edge_type: EdgeType | None = None
    ) -> list[Edge]:
        cached = self._in_cache.get(dst)
        if cached is None or cached[0] != self._topo_version:
            out = []
            for src, et in self._incoming.get(dst, set()):
                e = self.edges.get((src, dst, et))
                if e is not None:
                    out.append(e)
            # [DETERMINISM §9] canonical order; cached (see _topo_version).
            out.sort(key=lambda e: (e.parent, e.edge_type.value))
            self._in_cache[dst] = (self._topo_version, out)
        else:
            out = cached[1]
        if edge_type is None:
            return list(out)
        return [e for e in out if e.edge_type == edge_type]

    def _remove_edge(self, key: tuple[int, int, EdgeType]) -> None:
        e = self.edges.pop(key, None)
        if e is None:
            return
        self._topo_version += 1
        s = self._outgoing.get(e.parent)
        if s is not None:
            s.discard((e.child, e.edge_type))
            if not s:
                self._outgoing.pop(e.parent, None)
        s = self._incoming.get(e.child)
        if s is not None:
            s.discard((e.parent, e.edge_type))
            if not s:
                self._incoming.pop(e.child, None)

    def step_28_update_edges(self, t: int) -> None:
        """Commit Binder observations for t and age unobserved edges."""
        beta_edge = P.BETA_W
        to_remove = []
        for key, edge in self.edges.items():
            observed = edge.observed_at == t
            edge.inactive_time = 0 if observed else edge.inactive_time + 1
            signal = edge.pending_signal if observed else 0.0
            if signal < 0.0:
                signal = 0.0
            elif signal > 1.0:
                signal = 1.0
            if not edge.initialized:
                edge.weight = signal
                edge.initialized = True
            else:
                edge.weight = beta_edge * edge.weight + (1.0 - beta_edge) * signal
            if edge.inactive_time >= P.TAU_EDGE_INACTIVE:
                to_remove.append(key)

        for key in to_remove:
            self._remove_edge(key)
```

### `contracts/digests.py:20-27` — def `settings_digest`

```python
def settings_digest() -> str:
    """Hash the current values of the declared live production parameters."""
    import contracts._text as P
    import contracts._text as _text

    names = sorted(name for name in vars(_text) if name.isupper() and not name.startswith("_"))
    values = tuple((name, getattr(P, name)) for name in names)
    return hashlib.sha256(repr(values).encode()).hexdigest()
```

### `contracts/digests.py:9-17` — def `source_digest`

```python
def source_digest(root: Path, names: Iterable[str]) -> str:
    """Hash relative paths and normalized file contents in a stable order."""
    h = hashlib.sha256()
    for name in sorted(names):
        path = root / name
        data = path.read_bytes() if path.is_file() else b"<missing>"
        h.update(name.encode() + b"\0")
        h.update(hashlib.sha256(data.replace(b"\r\n", b"\n")).digest())
    return h.hexdigest()
```

### `contracts/graph_types.py:18-77` — class `Subgraph`

```python
class Subgraph:
    """Minimal structural representation for prediction scoping and
    containment. Kept in this module so prediction does not depend on
    mapper/consolidator structures before they exist."""

    nodes: FrozenSet[int] = field(default_factory=frozenset)
    edges: FrozenSet[Tuple[int, int, EdgeType]] = field(default_factory=frozenset)

    # [C1] Optional per-edge structural arrangement parameters.
    # Excluded from __eq__ so Subgraph equality still compares only
    # structural content.
    edge_params: Dict[Tuple[int, int, EdgeType], EdgeParams] = field(
        default_factory=dict, compare=False
    )

    # [v32 CONTENT TIER] Optional edge weights for content-tier pooling:
    # records how many instance edges collapsed into each content edge.
    # Excluded from __eq__ so Subgraph equality still compares only
    # structural content. NOTE: Subgraph is a non-frozen @dataclass, so
    # __hash__ is already None and Subgraph is unhashable; this field
    # changes nothing about that. Do not make Subgraph frozen to "fix"
    # the field — that would change behavior for no consumer's benefit.
    weights: Dict[Tuple[int, int, EdgeType], float] = field(
        default_factory=dict, compare=False
    )
    # [v32.2 GRADED] Per-node weight / mass. Semantic shift mid-pipeline:
    #   - At materialization: intersection consistency prior ∈ [0, 1].
    #   - After _content_discriminative_filter: final mass.
    # Fallback contract for readers:
    #   - Empty dict → treat every element as mass 1.0.
    #   - Non-empty dict, missing key → treat the element as mass 0.0.
    node_weights: Dict[int, float] = field(
        default_factory=dict, compare=False
    )

    # [V9 Track 2 — B.26 / B.11] Occupancy metadata: which 2D anchor each
    # pattern node was built from, and the scene's T-junctions.
    #
    # compare=False is REQUIRED on both. Without it, Subgraph equality
    # starts comparing occupancy, which silently invalidates every cached
    # structural comparison downstream (mcs_score's memo, the
    # consolidation buffer, map_all's _match_cache). The existing
    # `weights` / `node_weights` fields set the precedent.
    #
    # Empty means "unknown", not "no anchors": consumers must treat an
    # absent entry as missing data (the same fallback contract the
    # node_weights docstring states) rather than as position (0, 0).
    # Populated by B.26's registry; until then both stay at the default.
    anchor_of_node: Dict[int, Tuple[float, float]] = field(
        default_factory=dict, compare=False
    )
    t_junctions: FrozenSet = field(default=frozenset(), compare=False)

    # Per-window graded signature overlay, excluded from graph identity. This
    # never mutates the graph registry's coarse pattern-node signature.
    signature_overrides: Dict[int, Any] = field(default_factory=dict, compare=False)
    perceptual_prepared: bool = field(default=False, compare=False)

    def is_empty(self) -> bool:
        return not self.nodes and not self.edges
```

### `contracts/graph_types.py:113-141` — def `anchor_positions_for`

```python
def anchor_positions_for(
    nodes,
    *sources,
) -> Dict[int, Tuple[float, float]]:
    """[V9 Track 2 - B.26] node -> (x, y), from the first source that knows
    the node.

    Sources are either mappings (a parent Subgraph's `anchor_of_node`) or
    single-node lookups (`ConceptGraph.pattern_node_position`). The lookup
    form exists so the consolidation hot paths do not materialize a full
    copy of the registry per candidate subgraph: `_minimize_core` rebuilds
    a Subgraph for every node and edge it tries to remove.

    Only nodes with known geometry appear in the result. A Subgraph over
    nodes minted outside the Binder carries occupancy for the resolvable
    subset and nothing else -- never a placeholder, and never (0, 0), which
    would be indistinguishable from a real anchor at the origin.
    """
    out: Dict[int, Tuple[float, float]] = {}
    for nid in nodes:
        for src in sources:
            if not src:
                continue
            getter = getattr(src, "get", None)
            p = getter(nid) if getter is not None else src(nid)
            if p is not None:
                out[nid] = p
                break
    return out
```

### `contracts/graph_types.py:79-111` — def `edge_params_for`

```python
def edge_params_for(cg, edges) -> Dict[Tuple[int, int, Any], Any]:
    """[Pass 24] Look up EdgeParams for `edges` in a ConceptGraph edge store.

    Every Subgraph construction site must call this. `Subgraph.edge_params`
    defaults to an empty dict, and `_mcs_accumulate` falls back to an
    ungraded `param_sim` whenever BOTH query and core params are missing --
    so an unpopulated Subgraph silently disables graded edge matching for
    the whole classification path rather than raising.

    DETERMINISM: `edges` is a frozenset whose members embed EdgeType enum
    members, whose default hash is identity-based and therefore varies with
    memory addresses between runs. Keys are therefore visited in a canonical
    sorted order (by int endpoints then et.value), so that an undirected edge
    present under both orientations always resolves the same way.
    """
    store = getattr(cg, "edges", None)
    if not store:
        return {}
    ordered = sorted(
        edges,
        key=lambda e: (min(e[0], e[1]), max(e[0], e[1]),
                       getattr(e[2], "value", 0)),
    )
    out: Dict[Tuple[int, int, Any], Any] = {}
    for src, dst, et in ordered:
        key = _canonical_edge_key(src, dst, et)
        edge_obj = store.get(key) or store.get((src, dst, et))
        if edge_obj is None:
            continue
        params = getattr(edge_obj, "params", None)
        if params is not None:
            out.setdefault(key, params)
    return out
```

### `contracts/hashing.py:176-182` — def `_detection_sort_key`

```python
def _detection_sort_key(d: Detection) -> Tuple[Any, ...]:
    return (
        d.k,
        _node_signature_hash(d.sigma),
        serialize_value(d.alpha),
        d.t,
    )
```

### `contracts/hashing.py:184-190` — def `_node_signature_hash`

```python
def _node_signature_hash(sigma: TypedSignature) -> bytes:
    """§4.13: OPAQUE → serialize_int(hash_value); CANONICAL → hash_128."""
    if sigma.kind == "OPAQUE":
        return serialize_int(sigma.hash_value)
    if sigma.kind == "CANONICAL":
        return hash_128(sigma.serialize())
    raise ValueError(f"Unknown sigma kind: {sigma.kind}")
```

### `contracts/hashing.py:157-168` — def `clamp`

```python
def clamp(x: float, lo: float, hi: float) -> float:
    # [A2] NaN-safe: max(lo, min(hi, nan)) == hi would fabricate a maximal
    # reading from missing evidence.  NaN returns the lo bound (the
    # neutral floor); +/-inf still saturate to hi/lo naturally.
    # [FIX-2] WARNING for SIGNED callers: at lo=-1 the returned floor is
    # bin 0 -- a maximal NEGATIVE vote.  Signed callers must
    # math.isfinite-guard before clamping (see fixed_features/base.py
    # _run_position / _run_orientation_gabor).
    x = float(x)
    if x != x:
        return float(lo)
    return max(lo, min(hi, x))
```

### `contracts/hashing.py:112-123` — def `hash_64`

```python
def hash_64(data: bytes) -> int:
    """Canonical 64-bit unsigned little-endian SHA-256 slice.

    Return range is [0, 2^64 - 1]. Note that Python's `hash()` builtin
    operates on signed Py_hash_t (= signed 64-bit on all mainstream
    platforms), so any cached value intended to be returned from
    `__hash__` must be masked via `hash_64_signed` to fit [0, 2^63 - 1].

    Used for: OPAQUE TypedSignature hash_value (§4.13), tie-breaker
    hashes in the current architecture, and all legacy v30 callers.
    """
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little", signed=False)
```

### `contracts/hashing.py:125-133` — def `hash_64_signed`

```python
def hash_64_signed(data: bytes) -> int:
    """64-bit hash masked to fit in Py_ssize_t (positive signed 64-bit).

    Use this for any value that will be returned from `__hash__`. Using
    the raw `hash_64` for that purpose causes silent truncation by
    CPython's `PyLong_AsSsize_t`, breaking the contract
    `hash(obj) == obj._hash_cache`.
    """
    return hash_64(data) & 0x7FFFFFFFFFFFFFFF
```

### `contracts/hashing.py:54-62` — def `serialize_bytes`

```python
def serialize_bytes(b: bytes) -> bytes:
    """Length-prefixed byte-string serialization.

    Note: serialize_bytes(b"") and serialize_int(0) produce identical bytes
    (both are 8 zero bytes). Callers know which type they are passing; the
    collision is theoretical. A future revision that requires type-tagged
    serialization would need to add a tag to both functions consistently.
    """
    return serialize_int(len(b)) + b
```

### `contracts/hashing.py:34-52` — def `serialize_float`

```python
def serialize_float(x: float) -> bytes:
    """Fixed-point float serialization at 1e-6 resolution.

    Non-finite floats are rejected. The system's values are bounded, but
    a defensive guard catches upstream NaN/inf at the boundary rather than
    letting it propagate into a confusing failure inside math.floor.

    Note: serialize_float(0.0) and serialize_int(0) produce identical bytes.
    Callers know which type they are passing; the collision is theoretical.
    A future revision that requires type-tagged serialization would need
    to add a tag to both functions consistently.
    """
    if math.isnan(x) or math.isinf(x):
        raise ValueError(f"Cannot serialize non-finite float: {x}")
    if x >= 0:
        scaled = math.floor(x * 1_000_000 + 0.5)
    else:
        scaled = math.ceil(x * 1_000_000 - 0.5)
    return serialize_int(int(scaled))
```

### `contracts/hashing.py:18-32` — def `serialize_int`

```python
def serialize_int(x: int) -> bytes:
    x = int(x)
    cached = _SERIALIZE_INT_CACHE.get(x)
    if cached is not None:
        return cached
    if -(2**63) <= x < 2**63:
        data = struct.pack("<q", x)
    elif 0 <= x < 2**64:
        data = struct.pack("<Q", x)
    else:
        raise ValueError(f"Integer out of range for 64-bit serialization: {x}")
    if len(_SERIALIZE_INT_CACHE) >= _SERIALIZE_INT_CACHE_MAX:
        _SERIALIZE_INT_CACHE.clear()
    _SERIALIZE_INT_CACHE[x] = data
    return data
```

### `contracts/hashing.py:78-85` — def `serialize_set`

```python
def serialize_set(elems: List[bytes]) -> bytes:
    """Length-prefixed, order-independent set serialization.

    Elements are sorted lexicographically before joining, so set iteration
    order does not affect the output. Length-prefixed for the same
    ambiguity-elimination reason as serialize_tuple.
    """
    return serialize_int(len(elems)) + b"".join(sorted(elems))
```

### `contracts/hashing.py:64-76` — def `serialize_tuple`

```python
def serialize_tuple(elems: List[bytes]) -> bytes:
    """Length-prefixed tuple serialization.

    Output = serialize_int(len(elems)) + b"".join(elems). Unambiguous:
    no two distinct lists of bytes can produce the same output. This
    replaces the v30 scheme (empty -> b'\\x00', otherwise join), which had
    a theoretical collision between the empty tuple and a singleton tuple
    containing b'\\x00'.

    Every tuple-derived hash in v31 uses this encoding. Do not change it
    after v31 hashing is in production.
    """
    return serialize_int(len(elems)) + b"".join(elems)
```

### `contracts/hashing.py:87-110` — def `serialize_value`

```python
def serialize_value(value: Any) -> bytes:
    """Universal deterministic serialization for heterogeneous role values."""
    if isinstance(value, bool):
        return serialize_int(1 if value else 0)
    elif isinstance(value, int):
        return serialize_int(value)
    elif isinstance(value, float):
        return serialize_float(value)
    elif isinstance(value, str):
        return serialize_bytes(value.encode("utf-8"))
    elif isinstance(value, bytes):
        return serialize_bytes(value)
    elif hasattr(value, "serialize") and callable(value.serialize):
        return value.serialize()
    elif isinstance(value, tuple):
        return serialize_tuple([serialize_value(v) for v in value])
    elif isinstance(value, (set, frozenset)):
        return serialize_set([serialize_value(v) for v in value])
    elif isinstance(value, list):
        return serialize_tuple([serialize_value(v) for v in value])
    elif value is None:
        return b"\x00"
    else:
        return serialize_bytes(f"{type(value).__name__}:{value}".encode("utf-8"))
```

### `contracts/junction_families.py:2-2` — const `JUNCTION_FAMILY_EXTENSIONS`

```python
JUNCTION_FAMILY_EXTENSIONS = ("L", "Arrow")
```

### `contracts/place_key.py:66-67` — def `is_place_lens`

```python
def is_place_lens(lens: str) -> bool:
    return str(lens) in place_lenses()
```

### `contracts/place_key.py:57-63` — def `place_layer_on`

```python
def place_layer_on() -> bool:
    """The dark flag."""
    try:
        import contracts._text as P
    except ImportError:
        return False
    return bool(getattr(P, "FE_PLACE_LAYER", False))
```

### `contracts/place_key.py:94-107` — def `salted_sig_hash`

```python
def salted_sig_hash(lens: str, sig_hash: bytes, anchor: Any) -> bytes:
    """The node key's second element, salted with the place's anchor.

    Flag off, or a non-place lens, returns `sig_hash` UNCHANGED, so the default
    graph cannot move.
    """
    if not place_layer_on() or not is_place_lens(lens):
        return sig_hash
    h = hashlib.sha256()
    h.update(b"place|")
    h.update(bytes(sig_hash))
    h.update(b"|")
    h.update(_anchor_bytes(anchor))
    return h.digest()[:16]
```

### `contracts/place_key.py:115-127` — def `sig_hash_of`

```python
def sig_hash_of(det: Any) -> bytes:
    """The salted signature hash for a DETECTION (the one call sites should use).

    Every place that builds a `(lens, hash)` pair -- a mint, a lookup, a
    presence set, an onset table -- must agree, or a salted node gets an
    unsalted twin that nothing can find.  Measured: salting only the mint sites
    made the graph LOSE its Orientation/Texture/Color/Boundary nodes entirely
    (657 -> 496), because every downstream lookup was still unsalted.
    """
    from contracts.hashing import _node_signature_hash
    lens = getattr(det, "k", "")
    return salted_sig_hash(lens, _node_signature_hash(getattr(det, "sigma", None)),
                           getattr(det, "alpha", None))
```

### `contracts/population.py:46-67` — class `PopAxis`

```python
class PopAxis:
    """One tuning-curve axis of a population code.

    name      : stable identifier (documentation + diagnostics)
    n_bins    : number of tuning curves on the axis
    circular  : True if the axis wraps (last bin adjacent to first)
    sigma_bins: tuning width, in bins
    weight    : contribution to the combined similarity (>= 0)
    """
    name: str
    n_bins: int
    circular: bool = False
    sigma_bins: float = DEFAULT_SIGMA_BINS
    weight: float = 1.0

    def __post_init__(self):
        if self.n_bins <= 0:
            raise ValueError(f"PopAxis {self.name!r}: n_bins must be > 0")
        if self.sigma_bins <= 0.0:
            raise ValueError(f"PopAxis {self.name!r}: sigma_bins must be > 0")
        if self.weight < 0.0:
            raise ValueError(f"PopAxis {self.name!r}: weight must be >= 0")
```

### `contracts/population.py:195-215` — def `mixture_bins`

```python
def mixture_bins(center_bins_list: Sequence[float], axis: PopAxis,
                 weights: Optional[Sequence[float]] = None) -> Tuple[float, ...]:
    """A break-stable distribution: the normalised sum of member bumps.

    Used for ensembles (a chain has a DISTRIBUTION of member orientations, not a
    single mean). Weights default to uniform.
    """
    n = axis.n_bins
    acc = [0.0] * n
    if not center_bins_list:
        return tuple(1.0 / n for _ in range(n))
    if weights is None:
        weights = [1.0] * len(center_bins_list)
    for c, w in zip(center_bins_list, weights):
        bump = soft_bump_bins(c, axis)
        for j in range(n):
            acc[j] += float(w) * bump[j]
    total = sum(acc)
    if total <= 0.0:
        return tuple(1.0 / n for _ in range(n))
    return tuple(a / total for a in acc)
```
