### `perception/chain_formation.py:1052-1200` — def `continuous_orientations`

```python
def continuous_orientations(
    complex_: np.ndarray, peaks: List[Dict], sfs: Optional[np.ndarray] = None
) -> np.ndarray:
    """[Q1 Route A] Continuous orientation per peak, from the field's complex
    energy.

    The discrete `theta` each peak carries is the ARGMAX over cached
    orientation bins, which quantises the local direction onto a fixed grid.
    Measured on real ETH-80 peaks, that quantisation is large: the median
    nearest-neighbour alignment deviation between two peaks on the same
    contour is 47 degrees, against a 35-degree bound set from geometry. So
    the discrete theta is too coarse for the alignment rule to recover the
    links it should.

    A first attempt sampled the field's `simple` array at the peak's own bin
    instead. That is the wrong quantity: `simple`'s third axis holds the
    Gabor even/odd PAIR, so `atan2(odd, even)` is the carrier phase, which
    is arbitrary. The energy envelope over the theta bins is the orientation
    information, which is what this uses.

    `complex_` is the field's energy with shape (n_theta, n_sf, H, W) on a
    PI-PERIODIC axis: channel i is centred on ``i * pi / n_theta`` (see
    perception/filters.py), so the doubled-angle mean below is a DIRECTION on
    the same pi-periodic axis, which is what the caller folds mod pi anyway.

    At a peak's coordinate the energy as a function of theta peaks around the
    local direction; an ENERGY-WEIGHTED CIRCULAR MEAN of that curve gives a
    sub-bin direction. The mean is circular because the theta axis wraps at
    2*pi, and energy-weighted so a narrow confident response dominates while
    a flat ambiguous spread contributes its own mean.

    Peaks whose bin pair or coordinates fall outside the field, or whose
    weighted curve is degenerate, fall back to the discrete theta so the
    array is always the same length as ``peaks`` and index-aligned.

    [B38] WHICH BIN, AND AT WHICH SCALE.  Two corrections, both to the input of
    the estimator rather than to the estimator:

    1. The centre bin is the ARGMAX OF THE CURVE BEING READ, not the peak's
       stored ``theta_idx``.  ``theta_idx`` is the argmax of `integration` (the
       accumulated association field) while this function reads `complex_` (the
       divisive-normalised energy envelope): two different arrays, so the
       parabola was being fitted around a bin the read curve does not peak at.
       `integration` accumulates along a contour and is inflated by any other
       structure inside the filter's support, so its argmax can be perpendicular
       to the contour the peak sits on; the normalised energy is not.
    2. The scale is the field's MEDIAN-WAVELENGTH channel, passed in as ``sfs``,
       not the peak's own ``sf_idx``.  ``sf_idx`` is chosen by `extract_peaks`
       as the argmax over scales of the RAW integration maximum, and raw
       integration grows with scale, so it selects the coarsest channel for
       every peak -- measured: `sf_idx == 0` for 95/95, 94/94 and 84/84
       on-contour peaks in box_over_box, cylinder_over_box and f_haze_a, i.e.
       the index carries no information at all (B39, reported not fixed: it also
       makes the peak's `sf`, `sf_cycles_per_px` and `sf_axis_pos` slots
       constant).  The coarsest channel is also the most contaminated: at
       (43,92) on f_haze_a's far box top edge -- a HORIZONTAL contour -- the
       near box's vertical edge 14 px away is inside its support, and the
       integration argmax there is 112.5 deg against the energy argmax's 7.5
       deg.  The median wavelength is the field's own characteristic scale and
       the one every distance bound in this module is denominated in
       (`max_gap = chain_max_gap_factor * median_wavelength`), so the
       orientation the alignment gate compares is read at the scale the gate's
       other bounds are measured in.  With ``sfs`` omitted the caller's previous
       behaviour (the peak's own ``sf_idx``) is kept.

    Scored against the RENDERER's own contour direction (the principal axis of
    the object's boundary pixels within 3 px of the peak; `_u13_orient.py`,
    straight-run peaks only, 246 peaks over 3 scenes, axial error in degrees):

        estimator                                   p50    p90    max   >35.3 deg
        theta_idx (integration argmax, shipped)     7.50   7.50  89.97    0.0244
        complex argmax, peak's own sf               7.51   8.02  89.65    0.0081
        complex argmax, median-wavelength scale     7.50   7.62  35.99    0.0041
        complex argmax, most coherent scale         7.50   7.53  51.34    0.0041
        complex argmax, all scales summed           7.50   7.70  86.69    0.0081

    (7.5 deg is the floor: the bank's 12 bin centres are 7.5 + 15k deg and the
    corpus's contours are axis-aligned.)  The median-scale reading is used
    because it is derived from a quantity the module already has, not because it
    wins the table -- it ties the coherence-selected reading and beats the rest.

    Downstream effect, measured on 1099 truth-adjacent same-object peak pairs
    over 14 development scenes (`_u13_links.py`): the ALIGNMENT gate is the only
    geometric gate that refuses a real contour link (bend 0, wiggle 0, end-stop
    0, tree 0), and it refuses 158 of 1099 = 14.4% of them.  Those refusals are
    what breaks the occluded contour into the 2-member chains and the isolated
    peaks the T-junction rule cannot use.
    """
    n_theta, n_sf = complex_.shape[0], complex_.shape[1]
    _h, _w = complex_.shape[2], complex_.shape[3]
    # [B38] The field's characteristic scale: the channel whose wavelength is
    # closest to the median wavelength of the bank's own frequency ladder.
    read_sf: Optional[int] = None
    if sfs is not None:
        arr = np.asarray(sfs, dtype=np.float64).ravel()
        if arr.size == n_sf and np.all(arr > 0.0):
            wl = 1.0 / arr
            med = float(np.median(wl))
            if math.isfinite(med) and med > 0.0:
                read_sf = int(np.argmin(np.abs(wl - med)))
    # [C] The bank's orientation axis is PI-PERIODIC ([0, pi), n_theta
    # bins), so the bin centres go on that axis and the weighted mean is
    # taken on the DOUBLED angle (the standard way to average an axial
    # quantity) and halved at the end. (The previous code used the full
    # 2*pi axis, so the value was not comparable with the peak's own
    # `theta` -- it was 2x off.)
    bin_theta = [(math.pi * t / n_theta) for t in range(n_theta)]
    out = np.zeros(len(peaks), dtype=np.float64)
    window = 2
    offsets = range(-window, window + 1)
    for i, p in enumerate(peaks):
        fallback = float(p.get("theta", 0.0))
        si = read_sf if read_sf is not None else int(p.get("sf_idx", 0))
        x = int(p.get("x", 0))
        y = int(p.get("y", 0))
        if not (0 <= si < n_sf) or not (0 <= y < _h and 0 <= x < _w):
            out[i] = fallback
            continue
        energies = complex_[:, si, y, x].astype(np.float64)
        # [B38] the centre bin is this curve's own argmax: the parabola below
        # refines the peak OF THE ARRAY BEING READ, and `theta_idx` is the
        # argmax of a different array (`integration`).
        ti = int(np.argmax(energies))
        if not (0 <= ti < n_theta):
            out[i] = fallback
            continue
        idxs = [(ti + d) % n_theta for d in offsets]
        ws = np.array([max(0.0, float(energies[k])) for k in idxs])
        if ws.sum() <= 1e-12:
            out[i] = fallback
            continue
        # [C] The sub-bin estimate: a PARABOLIC interpolation of the
        # peak. The energy-weighted mean over a five-bin window is
        # sensitive to the profile's SHAPE, and the shape differs
        # between resolutions (the Gabor's orientation bandwidth in
        # pixels is fixed), so the chain's orientation statistics were
        # not scale-stable. The quadratic through the peak bin and its
        # two neighbours uses the peak and its curvature, and degrades
        # to the bin centre when the peak is flat.
        y0 = float(energies[(ti - 1) % n_theta])
        y1 = float(energies[ti])
        y2 = float(energies[(ti + 1) % n_theta])
        denom = y0 - 2.0 * y1 + y2
        offset = 0.0
        if abs(denom) > 1e-12:
            offset = 0.5 * (y0 - y2) / denom
        offset = max(-0.5, min(0.5, offset))
        out[i] = (bin_theta[ti] + offset * (math.pi / n_theta)) % math.pi
    return out
```

### `perception/chain_formation.py:2541-2607` — def `form_chains`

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
    closure_keys = set(g.get("geo_keys", ())) - cut_keys
    comps = _components_of(tree, g["n"], keep_isolated=True)
    return _chains_from(
        g, comps, tree, keys, chain_min_peaks, closure_keys=closure_keys
    )
```

### `perception/chain_polylines.py:571-584` — def `chain_is_closed`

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

### `perception/chain_polylines.py:587-611` — def `chain_polylines`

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

### `perception/chain_polylines.py:257-359` — def `order_ring_positions`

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

### `perception/contour_field.py:244-280` — def `field_fingerprint`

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

### `perception/contour_field.py:1608-1740` — def `field_from_luminance`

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

### `perception/contour_field.py:339-343` — def `front_end_scale`

```python
def front_end_scale(h: int, w: int) -> float:
    """Image-diagonal ratio versus the reference. 1.0 at 256x256."""
    return math.hypot(float(h), float(w)) / max(
        _FRONT_END_REF_DIAGONAL_PX, 1e-6
    )
```

### `perception/contour_field.py:433-473` — def `v1_responses`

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

### `perception/contour_peak.py:198-332` — def `peaks_to_contour_peak_detections`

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

### `perception/contour_structure.py:168-228` — def `_detect_t_junctions`

```python
def _detect_t_junctions(
    regions: List[Dict[str, Any]],
) -> List[Tuple[int, int, Tuple[float, float], float]]:
    """[v9] Geometric T-junction detection. Returns
    [(stem_region_idx, top_region_idx, contact_point, confidence)]."""
    tjs: List[Tuple[int, int, Tuple[float, float], float]] = []
    for i, r_stem in enumerate(regions):
        poly_stem = r_stem.get("boundary_polyline", [])
        if not poly_stem or len(poly_stem) < 2:
            continue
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
                if top_arc < P.T_JUNCTION_MIN_FOREIGN_ARC:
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
                if best_d > P.T_JUNCTION_MAX_GAP:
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
                gap_conf = 1.0 - best_d / P.T_JUNCTION_MAX_GAP
                perp_conf = 1.0 - perp_dev / P.T_JUNCTION_MAX_PERP_DEV
                len_conf = min(
                    1.0, top_arc / (2.0 * P.T_JUNCTION_MIN_FOREIGN_ARC)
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

### `perception/contour_structure.py:230-414` — def `_detect_vertex_junctions`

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

### `perception/contour_structure.py:429-625` — def `_extract_association_field_contours`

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

            for dx, dy in neighbor_offsets:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < w and 0 <= ny < h) or used[ny, nx]:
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
        is_closed = (d_close <= 3.0 * scale and len(full_pts) >= 16)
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

### `perception/contour_structure.py:417-427` — def `_front_end_scale`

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

### `perception/contour_structure.py:28-44` — def `_local_edge_at`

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

### `perception/depth.py:23-34` — def `_extract_member_anchors`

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

### `perception/depth.py:116-172` — def `spatial_clustering`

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
    components: List[List[Detection]] = []
    assigned: Set[Detection] = set()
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
            for other in dets:
                if other in assigned:
                    continue
                p_other = anchor_positions.get(other.alpha)
                if p_other is None or len(p_other) < 2:
                    continue
                if math.hypot(p_curr[0] - p_other[0], p_curr[1] - p_other[1]) <= radius:
                    comp.append(other)
                    assigned.add(other)
                    stack.append(other)
        components.append(comp)
    return components
```

### `perception/fragment_ownership.py:574-712` — def `fragment_ownership_records`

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
        from perception.interior_field import interior_field_for
        interior = interior_field_for(observation, luminance=lum)
    except Exception:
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
            ))

    _pair_edges(fragments)

    records: List[Dict[str, Any]] = []
    for f in fragments:
        n = max(1, f["n_chain"])
        signed = max(-1.0, min(1.0, float(f["signed"])))
        records.append(dict(
            alpha=f["alpha"],
            partner=f["partner"],
            neighbor=f["neighbor"],
            signed=signed,
            curvature=max(-1.0, min(1.0, float(f["curv"]))),
            arc=(f["index"] + 0.5) / n,
            strength=abs(signed),
            vertex=int(f["index"]),
            pos=(float(f["pos"][0]), float(f["pos"][1])),
            normal=(float(f["normal"][0]), float(f["normal"][1])),
            turn=max(-1.0, min(1.0, float(f["curv"]))),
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

### `perception/interior_field.py:466-535` — def `interior_field_for`

```python
def interior_field_for(observation: Any = None,
                       luminance: Any = None,
                       chroma: Any = None) -> Optional[Dict[str, np.ndarray]]:
    """Share one interior field per observation, memoised by content hash +
    fingerprint (module-level, bounded). Returns None when no luminance is
    reachable."""
    cached = None
    if observation is not None:
        c = getattr(observation, "_interior_field_cache", None)
        if isinstance(c, dict) and "interior" in c:
            cached = c
    lum = luminance
    if lum is None and observation is not None:
        getter = getattr(observation, "get_luminance", None)
        if callable(getter):
            lum = getter()
    if lum is None:
        # [U30 D7] The observation's cached field is only handed back when
        # the fingerprint it was computed under is still the current one.
        # Without this check the observation cache silently outlived
        # changes to any INTERIOR_* constant that moved enclosure — the
        # cached field was handed back with no parameters verification at
        # all.  Unverifiable -> abstain (the caller keeps its own
        # default), never a stale field.
        fp = getattr(observation, "_interior_field_fingerprint", None)
        if (cached is not None
                and fp is not None
                and fp == interior_fingerprint()):
            return cached
        return None
    arr = np.asarray(lum)
    if arr.ndim == 3:
        from perception.filters import luminance_adapt, opponent_channels
        opp = opponent_channels(arr.astype(np.float32))
        if chroma is None:
            # [M53 / D1] Preserve opponent chroma when an RGB image is passed directly.
            chroma = np.stack([opp[..., 1], opp[..., 2]], axis=-1).astype(np.float32)
        arr = luminance_adapt(opp[..., 0])
    if arr.ndim != 2:
        return cached
    arr = arr.astype(np.float32, copy=False)
    if chroma is None:
        chroma = _chroma_planes(observation)
    else:
        chroma = np.asarray(chroma, dtype=np.float32)
    key = _cache_key(arr)
    if chroma is not None:
        #: [M38 / F8] the field now depends on the colour as well as on the luminance, so the
        #: content hash must too -- otherwise two frames with the same grey and different
        #: colours share one cached field.
        key = key + (":c" + str(zlib.crc32(np.ascontiguousarray(chroma).tobytes()) & 0xFFFFFFFF),)
    if cached is not None and getattr(
            observation, "_interior_field_cache_key", None) == key:
        return cached
    hit = _CACHE.get(key)
    if hit is None:
        hit = interior_field(arr, chroma=chroma)
        size = int(P.INTERIOR_FIELD_CACHE_SIZE)
        if size > 0:
            if len(_CACHE) >= size:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[key] = hit
    if observation is not None:
        try:
            observation._interior_field_cache = hit
            observation._interior_field_cache_key = key
            observation._interior_field_fingerprint = interior_fingerprint()
        except (AttributeError, TypeError):
            pass
    return hit
```

### `perception/interior_field.py:374-427` — def `interior_weighted_sample`

```python
def interior_weighted_sample(
    plane: np.ndarray,
    interior: np.ndarray,
    x: float,
    y: float,
    radius: float,
    sigma: Optional[float] = None,
) -> Optional[float]:
    """Soft interior-weighted mean of `plane` around (x, y).

    The weight of each pixel is the product of the CONTINUOUS interior field
    (an enclosure strength in [0, 1], never thresholded) and a Gaussian falloff
    of radius `sigma` (default `radius`). No hard mask is ever formed: a pixel
    on the exterior simply contributes proportionally less, so a surface sample
    is pulled toward the enclosed material without a boundary cut. Returns None
    when the window falls entirely outside the plane or the weights vanish, so
    the caller can keep its own default rather than read a fabricated 0.
    """
    if plane is None or interior is None:
        return None
    p = np.asarray(plane, dtype=np.float64)
    enc = np.asarray(interior, dtype=np.float64)
    if p.ndim != 2 or enc.ndim != 2 or p.shape != enc.shape:
        return None
    h, w = p.shape
    r = max(1, int(math.ceil(float(radius))))
    s = float(sigma) if sigma and sigma > 0.0 else max(float(radius), 1e-6)
    x0, x1 = int(math.floor(x - r)), int(math.ceil(x + r))
    y0, y1 = int(math.floor(y - r)), int(math.ceil(y + r))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w - 1, x1), min(h - 1, y1)
    if x1 < x0 or y1 < y0:
        return None
    num = 0.0
    den = 0.0
    for yy in range(y0, y1 + 1):
        dy = (yy - y) / s
        for xx in range(x0, x1 + 1):
            dx = (xx - x) / s
            gw = math.exp(-0.5 * (dx * dx + dy * dy))
            iw = float(enc[yy, xx])
            if not math.isfinite(iw):
                continue
            wgt = gw * iw
            if wgt <= 0.0:
                continue
            v = float(p[yy, xx])
            if not math.isfinite(v):
                continue
            num += wgt * v
            den += wgt
    if den <= 1e-12:
        return None
    return float(num / den)
```

### `perception/ownership.py:67-75` — def `ownership_signed`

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

### caller `p6ext/runner.py:19-47` (references `DenseField`)

```python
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
from .projectors import Ortho, Pinhole, fit_pose
from .rigidity import (Persist, reference_cov, rigidity_2d_test,
                       rigidity_test, seam_test, perspective_relief_px)
from . import partgraph as _partgraph
from .memory_attention import (AttentionConfig, AttentionVerdict,
                               MemoryAttention, try_snapshot)
from .attention_cfg import get_attn
```

### caller `p6ext/runner.py:534-562` (references `coverage`)

```python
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
```

### caller `p6ext/runner.py:2056-2084` (references `coverage`)

```python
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
```

### caller `scripts/make_xray_z8b.py:382-410` (references `linear_grey`)

```python
            "radial_observable": bool(cue_rad.observable),
            "radial_abstain": cue_rad.abstain_reason,
            "radial_n_edges": len(cue_rad.ordinal_edges),
            "radial_sign_correct": ok_r, "radial_sign_total": tot_r,
            "yaw_ego_regime": obs_y.regime.name, "yaw_dorsal_abstain": cue_y.abstain_reason,
            "yaw_edges": len(cue_y.ordinal_edges)}

def render_l3_strip():
    """[Build Z8a L3] clipped-white readout: COLOUR blind at the paw
    (COLOUR[7]=1) while luminance validity keeps BOUNDARY[16]>0.05
    at the rim and STRUCTURE nonzero."""
    import types as _t
    from matching.m70 import placemap as PM
    from matching.m70 import frontend as FE
    from perception.filters import linear_grey
    h, w = 192, 256
    rng = np.random.default_rng(11)
    img = np.full((h, w, 3), 128, dtype=np.uint8)
    img = np.clip(img.astype(float) + rng.normal(0, 6, (h, w, 1)), 0, 255).astype(np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    blob = (xx-128)**2 + (yy-96)**2 <= 30**2
    img[blob] = (255, 255, 255)
    anchors, sigs, nodes = {}, {}, []; u = 0
    for y in range(8, h-4, 8):
        for x in range(8, w-4, 8):
            anchors[u] = (float(x), float(y)); cls = "Corner" if (x+y) % 2 == 0 else "Blob"
            sigs[u] = (cls, _t.SimpleNamespace(class_=cls.upper()))
            nodes.append(_t.SimpleNamespace(x=float(x), y=float(y), activity=0.5, theta=0.2, coh=0.7, scale_index=0, chroma=(0.0, 0.0))); u += 1
    field = _t.SimpleNamespace(nodes=tuple(nodes), maps={})
```

### caller `matching/m70/digests.py:1-22` (references `ROOT`)

```python
"""Source and settings provenance for M70 maps, geometries, and profiles."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from core.digests import settings_digest, source_digest
from graph.cache import ROOT, frontend_source_digest
from graph.recipe import ensure_recipe

_PACKAGE = Path(__file__).resolve().parent
_MAP_SOURCES = ("__init__.py", "contracts.py", "digests.py", "frontend.py", "placemap.py")
_GEOMS_SOURCES = _MAP_SOURCES + ("continuity.py", "graph_keys.py")


def m70_code_digest(root: Path | None = None) -> str:
    base = _PACKAGE if root is None else Path(root)
    return source_digest(base, (p.name for p in base.glob("*.py")))


def map_code_digest(root: Path | None = None) -> str:
    return source_digest(_PACKAGE if root is None else Path(root), _MAP_SOURCES)
```

### caller `matching/m70/digests.py:23-50` (references `ensure_recipe`)

```python


def geoms_code_digest(root: Path | None = None) -> str:
    return source_digest(_PACKAGE if root is None else Path(root), _GEOMS_SOURCES)


def provenance(pkg_root: Path | None = None, kind: str = "code", *,
               repo_root: Path | None = None) -> dict[str, str]:
    """Stamp the graph input, live settings, and only the requested artifact kind."""
    key, digest = {
        "map": ("map_code_digest", map_code_digest),
        "geoms": ("geoms_code_digest", geoms_code_digest),
        "code": ("m70_code_digest", m70_code_digest),
    }[kind]
    ensure_recipe()
    return {"settings_digest": settings_digest(),
            "frontend_digest": frontend_source_digest(ROOT if repo_root is None else Path(repo_root)),
            key: digest(pkg_root)}


def verify(stored: Mapping[str, str], pkg_root: Path | None = None,
           kind: str = "code", *, repo_root: Path | None = None) -> None:
    """Reject missing, stale, or wrong-kind provenance."""
    expected = provenance(pkg_root, kind, repo_root=repo_root)
    if stored != expected:
        changed = sorted(key for key in stored.keys() | expected.keys()
                         if stored.get(key) != expected.get(key))
        raise ValueError(f"stale M70 {kind} provenance: {', '.join(changed)}")
```

### caller `matching/m70/placemap.py:55-83` (references `_rgb01`)

```python
from matching.m70 import frontend
from matching.m70 import contracts as CT
from matching.m70.contracts import (COLOUR_CONSTANCY_MODES, READOUT_DIMS, READOUT_SCALES,  # noqa: F401
                                    Place, PlaceMap, PlaceReadouts)


# --- Stage 2 Step 3: implementation split behind this facade. ---
# Constants + v2 precompute live in placemap_v2_precompute (lowest
# sibling); frame/anchor selection in placemap_frame; per-place
# readouts in placemap_readouts.  All names re-exported here so
# every existing `matching.m70.placemap.<name>` path is unchanged.
from .placemap_v2_precompute import (TWO_PI, PLACE_TARGET, PLACE_MIN, PLACE_MAX, SUPPORT_FRAC, N_RINGS, N_SECTORS, COVERAGE_GATE, COUNT_VARIATION_MAX, OBJECT_CORE_FRAC, MIN_SEP_LADDER, MIN_SEP_RELAXED_FRAC, SECTOR_CENTERS, RING_RADII, BOUNDARY_DIM, COLOUR_DIM, SURFACE_DIM, STRUCTURE_DIM, SMOOTH_SIGMA_FRAC, RADIAL_R_NORM_MAX, POLARITY_COHERENCE_MIN, RADIAL_BLEND_LO, RADIAL_BLEND_HI, CURVATURE_COHERENCE_MIN, CURVATURE_GRAD_MIN, RGH_FLOOR, ISOTROPY_SHRINK, ORIENT_BINS, _FAMILY_BY_CLASS, _FAMILY_PRIORITY)
from .placemap_v2_precompute import (
    _uniform_border_stats, _snr_valid_mask, _luminance_snr_conf,
    _rgb01, _border_illuminant_gains, _lab_from_linear,
    _illuminant_valid_mask, _rgb_to_lab, colour_fields,
    _grad2_full, _view_precompute,
)
from .placemap_frame import (
    figure_weight_map, _pixel_figure_frame, _moment_seed,
    _weighted_object_frame, _place_figure_weight, _in_region,
    object_frame, _covered_mask, active_anchors,
    coverage, count_variation, map_gates,
)
from .placemap_readouts import (
    _family, _sig_family, isophote_curvature,
    smoothed_grey_grad, _polarity_and_coherence, _directed_frame,
    _box_mean, _sample, surface_activity_map,
    _polar_offsets, _sample_area, _gabor_wavelengths,
```

### caller `matching/m70/placemap.py:496-524` (references `srgb_to_linear`)

```python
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
```

### caller `matching/m70/placemap_frame.py:263-291` (references `load_view`)

```python
    ax = np.asarray([a[0] for a in acc_xy])
    ay = np.asarray([a[1] for a in acc_xy])
    d = np.min(np.hypot(active[:, None, 0] - ax[None, :],
                        active[:, None, 1] - ay[None, :]), axis=1)
    return d <= support_r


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
```

### caller `matching/m70/placemap_readouts.py:65-93` (references `linear_grey`)

```python
    """
    g2 = float(gx) * float(gx) + float(gy) * float(gy)
    if coherence < coherence_min or g2 <= max(float(grad_min), 0.0) ** 2:
        return 0.0
    num = -((float(gy) ** 2) * float(gxx)
            - 2.0 * float(gx) * float(gy) * float(gxy)
            + (float(gx) ** 2) * float(gyy))
    kappa = num / (g2 ** 1.5 + 1e-12)
    return float(np.clip(kappa * float(extent), -5.0, 5.0))


def smoothed_grey_grad(img, support_r):
    """[Build F2] log-luminance Gaussian-smoothed at sigma = support_r/8.

    Computes log(linear_grey + eps) so multiplicative dimming/exposure
    changes become additive constants and gradients are exposure invariant.
    A shadow/clip SNR mask zeros gradients in ultra-dark or clipped pixels
    (no explosion of dark noise, no fake edges from clipped highlights).
    Returns ``(grey, log_sm, gx, gy, grad_mag)``.
    """
    from scipy.ndimage import gaussian_filter
    from perception.filters import linear_grey
    grey = np.asarray(linear_grey(np.asarray(img)), dtype=np.float64)
    sigma = max(0.5, float(support_r) * SMOOTH_SIGMA_FRAC)
    log_g = np.log(np.maximum(grey, 0.0) + V2_LOG_EPS)
    sm = gaussian_filter(log_g, sigma=sigma)
    valid, _lin = _snr_valid_mask(grey, img)
    gy, gx = np.gradient(sm)
    gx = np.where(valid, gx, 0.0)
```

### caller `matching/m70/placemap_v2_precompute.py:62-90` (references `linear_grey`)

```python
#: directed-frame upgrade: below this object-centered radius the radial axis
#: is a short lever (unstable across views); use gradient polarity when the
#: local structure-tensor coherence clears this floor, else fall back.
RADIAL_R_NORM_MAX: float = 0.12
POLARITY_COHERENCE_MIN: float = 0.30
#: [v2.1] smooth frame-angle blend between polarity and radial over this
#: r_norm band, so moving a Place across 0.12 never flips its patch 180 deg.
RADIAL_BLEND_LO: float = 0.06
RADIAL_BLEND_HI: float = 0.24
#: [v2.1] signed isophote curvature floor: below this structure-tensor
#: coherence (or with a zero gradient) the curvature is 0.0 (no claim).
CURVATURE_COHERENCE_MIN: float = 0.15
#: [v2.2] gradient-magnitude floor (grey units / px on the smoothed grey):
#: a weak gradient cannot support a reliable curvature claim either.
#: [Build F2] `smoothed_grey_grad` now returns log(linear_grey + eps)
#: gradients (exposure invariant); gradients are d/dpx of log luminance.
#: [v2.2 BUG FIX] historical linear-light grey gradient units were in [0, 1]
#: (gradients 1e-4 .. 1e-1 per px), NOT
#: on a 0..255 scale -- the 0.5 floor was above the whole distribution
#: (max ~0.10), so `isophote_curvature` returned 0.0 at EVERY real anchor
#: and BOUNDARY[27] / Place.curvature_norm were identically zero.  0.5 on a
#: 0..255 grey is 0.5/255 = 0.00196 in these units.
CURVATURE_GRAD_MIN: float = 0.5 / 255.0
#: [v2.1] roughness denominator floor: flat zero-activity patches report
#: ~0, never 50.0 from dividing by 1e-6.
RGH_FLOOR: float = 0.05
#: [v2.1] axial-vector shrinkage pseudo-count: a single noisy dense node
#: cannot force isotropy to 0.0.
ISOTROPY_SHRINK: float = 3.0
```

### caller `matching/m70/placemap_v2_precompute.py:166-194` (references `srgb_to_linear`)

```python


V2_LOG_EPS = 1e-4
V2_SHADOW_MIN = 0.004          # linear luminance floor (ultra-dark abstains)
V2_CLIP_MAX = 0.985            # linear value near 1.0 = clipped highlight
V2_SHADOW_CONF = 0.01          # SNR confidence half-saturation luminance
V2_SNR_ABSTAIN = 0.20          # confidence below this abstains chroma
V2_VALID_FRAC_MIN = 0.50       # usable-pixel fraction below this abstains

def _snr_valid_mask(grey, rgb=None):
    """Pixel validity from shadow/clip SNR: valid dark texture ok, pure
    black / clipped highlights / noisy ultra-dark pixels abstain."""
    g = np.asarray(grey, dtype=np.float64)
    if rgb is not None:
        from perception.filters import srgb_to_linear
        arr = np.asarray(rgb, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[-1] >= 3:
            a = arr[..., :3]
            if a.size and float(np.max(a)) > 1.5:
                a = a / 255.0
            lin = srgb_to_linear(np.clip(a, 0.0, 1.0))
            max_ch = lin.max(axis=-1)
            valid = (g > V2_SHADOW_MIN) & (max_ch < V2_CLIP_MAX)
            return valid, lin
    valid = (g > V2_SHADOW_MIN) & (g < V2_CLIP_MAX)
    lin = np.stack([g, g, g], axis=-1)
    return valid, lin


```

### caller `matching/m70/placemap_v2_precompute.py:256-284` (references `M_srgb_to_xyz`)

```python
    means = border.mean(axis=0)
    target = float(np.mean(means))
    if target <= V2_SHADOW_MIN or float(np.min(means)) <= V2_SHADOW_MIN:
        return np.ones(3, dtype=np.float64)
    return target / np.maximum(means, 1e-4)


def _lab_from_linear(lin: np.ndarray
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CIELAB (D65) from linear-light sRGB already in hand -- the
    conversion tail of `_rgb_to_lab`, split out so callers that
    already linearized (`colour_fields`, `_view_precompute`) do not
    re-linearize (and re-estimate gains) on the border-illuminant
    path."""
    from perception.filters import M_srgb_to_xyz
    xyz = lin @ M_srgb_to_xyz.T
    wp = np.array([0.95047, 1.0, 1.08883])
    t = xyz / wp
    delta = 6.0 / 29.0
    f = np.where(t > delta ** 3, np.cbrt(np.clip(t, 1e-12, None)),
                 t / (3 * delta ** 2) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    A = 500.0 * (f[..., 0] - f[..., 1])
    B = 200.0 * (f[..., 1] - f[..., 2])
    return L, A, B


def _illuminant_valid_mask(lin: np.ndarray) -> np.ndarray:
    """[S2.2-15] THE shared border-illuminant validity definition:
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

### caller `p6ext/consensus.py:70-98` (references `GaborBank`)

```python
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
    CAUSE_NONE: "none",
    CAUSE_LUMINANCE_ONLY: "luminance_only",
```

### caller `p6ext/consensus.py:108-136` (references `GaborBank`)

```python
# [-0.5, 0.5]); +-1 uint8 JPEG ripples on a neutral wall are
# ~0.003 in opponent units, and dividing that by the 1e-3 Weber
# floor lit up seamless neutral walls (white validation frame:
# colour_only frac 0.38 / multi 0.53 on wall pixels).  Measured
# candidates on synthetic independent-channel +-1-level wall
# ripple + faint isoluminant steps + cat1/cat5 frames (white/cat3
# are report-only validation, never calibrated on): floor 0.01
# left ripple colour_hi at 0.74, 0.015 at 0.11, 0.02 at 0.005
# (~0), while faint/isoluminant seam bands stay fully typed at
# every candidate (edge denominator magnitude >> floor) and cat5
# frames are unchanged; cat1 colour_hi falls 0.471 -> 0.383 at
# 0.02 (reported in findings).  Shipped: 0.02 opponent units
# (~5 uint8 levels of chroma).
_COL_DENOM_FLOOR = 0.02
_BANK_CACHE: Dict[float, GaborBank] = {}


@dataclass(frozen=True)
class ConsensusConfig:
    """All thresholds/scales of the B layer.  ``lum_thr``/``chroma_thr``
    are activity-ratio thresholds (defaults = the front end's own
    ``DENSE_TAU`` node threshold, not fitted to any video — cat3
    remains an untouched generalization check); texture is in L*
    local-std units per pixel; motion in (px/frame) per pixel."""
    activity_scales: Tuple[int, ...] = (2, 4)  # isf indices for col/lum cues
    texture_sigma: float = 2.0    # local texture window (px)
    texture_offset: int = 4       # two-sided sampling offset (px)
    motion_sigma: float = 1.0     # flow smoothing before gradient (px)
    lum_thr: float = 0.25         # activity_lum ratio (== DENSE_TAU)
```

### caller `p6ext/tracking_view.py:3-31` (references `DenseField`)

```python
Stage-2 Step 2: verbatim move of ``_restrict_graph_nodes`` and
``tracked_view_input`` (incl. B1 capped borrowing/ego/stale-sidecar
propagation and B2 colour-continuity proposals via
``graph.b2_proposers``) out of ``p6ext.runner``; runner re-exports
both names so every import path stays stable.  Zero behaviour
change.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from perception.local_difference import DenseField
from matching.m70 import frontend


def _restrict_graph_nodes(graph: Any, keep_ids: Any) -> Any:
    """Prune a (deep-copied) ImageGraph to ``keep_ids`` nodes.

    [Build S] mirrors ``graph.build.without_classes``: the node set,
    edge set and every per-node/per-edge side dict are restricted
    together so no dangling edge or signature reference survives.
    Id matching is type-tolerant (graph node ids are ints; runner
    position maps may key them as str)."""
    from dataclasses import replace as _dc_rep
    keep = set(keep_ids) | {str(k) for k in keep_ids}

```

### caller `p6ext/tracking_view.py:412-428` (references `DenseField`)

```python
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

### caller `perception/chain_flanks.py:105-133` (references `luminance_adapt`)

```python


def planes_from_rgb(rgb: Any, *, linear_chroma: bool = False) -> Optional[Dict[str, Any]]:
    #: [Build L / #13 audit] the ``linear_chroma=False`` default is
    #: DELIBERATE: the lens consumers (lenses/v2.py, lenses/v4.py) and
    #: tests/test_m57_surface_hue.py call this with the default and
    #: were built on gamma-coded opponent channels, while
    #: local_difference._planes passes ``linear_chroma=True``
    #: explicitly.  Flipping the default here would silently change
    #: every lens flank plane; consumers that want linear chroma must
    #: say so (as local_difference does).
    """The front-end planes, from ONE luminance path, for every flank consumer.

    Before this existed, chain geometry came from
    `luminance_adapt(opponent_channels(rgb)[..., 0])` while the flank
    samplers read `compute_opponent_retinex(rgb)['lum_comp']`. Measured
    directly, those two planes differ by up to 0.95 in absolute value
    (retinex mean -0.06 / min -0.53 / max 0.87; adapted mean 0.48 / range
    0.40-0.60). A flank therefore had its contrast measured on a plane the
    chain it belongs to was never derived from.

    Both now use the SAME adapted luminance, so a flank's two samples and
    the contour linking them live on one plane. The opponent channels stay
    raw and signed: `luminance_adapt` is a Weber-regime divisive transform
    defined for luminance, and applying it to a signed red-green axis would
    map it into [0,1) and destroy the sign that ownership is computed from.
    """
    if rgb is None:
        return None
```

### caller `perception/chain_flanks.py:138-166` (references `compute_opponent_retinex`)

```python
        a = a.astype(np.float32) / 255.0
    from perception.filters import luminance_adapt, opponent_channels
    opp = opponent_channels(a.astype(np.float32), linear_chroma=linear_chroma)
    lum = luminance_adapt(opp[..., 0])
    if np.asarray(lum).ndim != 2 or np.asarray(lum).size == 0:
        return None
    return {"lum": np.asarray(lum, dtype=np.float64),
            "rg": np.asarray(opp[..., 1], dtype=np.float64),
            "by": np.asarray(opp[..., 2], dtype=np.float64)}


class ChannelSampler:
    """Nearest-pixel sampling of the channels that already exist.

    `channels` is the dict from `compute_opponent_retinex`-style extraction:
    a luminance plane plus opponent planes. Sampling is nearest-pixel with
    strict bounds: outside the plane yields FLANK_OUT_OF_BOUNDS so the caller
    can skip the flank instead of reading a border pixel.
    """

    def __init__(self, channels: Optional[Dict[str, Any]],
                 image_shape: Optional[Tuple[int, int]] = None):
        self.lum = None
        self.opp = None
        self.h = self.w = 0
        if channels:
            # planes_from_rgb layout first (lum / rg / by); then the
            # compute_opponent_retinex layout (lum_comp / rg_comp / by_comp)
            # so an older caller still resolves.
```

### caller `perception/chain_flanks.py:230-258` (references `GaborBank`)

```python
# described by a direction (the energy-weighted axial mean of the two orientations that straddle
# that side) and a strength, which is exactly the pair a texture step is made of.

#: How many orientations each side owns: the four bins nearest its side of the boundary line.
_TB_ORIENT_SIDE = 4


def _tb_bank(image_shape: Tuple[int, int], wavelength_px: float):
    """A three-band quadrature bank centred on the boundary's own wavelength.

    The middle band is the front end's own band nearest `1 / wavelength_px`; its two neighbours
    give the side's scale a measured spread instead of a constant.  Returned with the whole
    bank's geometry so every caller reads the same `theta` and `sf` vectors.
    """
    from perception.filters import GaborBank
    from perception.observation_2d import _front_end_scale
    import numpy as _np
    h, w = int(image_shape[0]), int(image_shape[1])
    full = GaborBank.build_default(_front_end_scale(h, w))
    sf = 1.0 / max(float(wavelength_px), 1e-6)
    i = int(_np.argmin(_np.abs(_np.log(_np.maximum(full.sf, 1e-12) / sf))))
    lo = max(0, min(int(len(full.sf)) - 3, i - 1))
    hi = min(int(len(full.sf)), lo + 3)
    lo = max(0, hi - 3)
    return full, lo, hi


def _tb_orient_energy(lum_plane: np.ndarray, image_shape: Tuple[int, int],
                      wavelength_px: float):
```

### caller `perception/contour_field.py:57-85` (references `GaborBank`)

```python

from __future__ import annotations

import hashlib
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import convolve as nd_convolve
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve

import parameters as P
from perception.filters import GaborBank


# =============================================================================
# Parameters
# =============================================================================

def _p(name: str, default):
    return getattr(P, name, default)


_FRONT_END_REF_DIAGONAL_PX = _p("FRONT_END_REF_DIAGONAL_PX",
                                362.0386719678744)

# [A5#6] The bank parameters are captured ONCE, here, and used by both the
```

### caller `perception/contour_field.py:270-298` (references `GaborBank`)

```python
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


# [BUG-03] Gabor bank cache keyed by (scale, parameter fingerprint)
_GABOR_BANK_CACHE: Dict[Tuple, GaborBank] = {}


def _check_field_bank(bank) -> None:
    """[A5#6] Verify the bank this module is about to read.

    `field_from_luminance` builds the spatial-frequency ladder from THIS
    module's constants and indexes it by the bank's channel axis, so a bank
    built with a different (n_theta, n_sf) would silently assign every
    wavelength to the wrong channel.  A non-square or even kernel would also
    break `_convolve_same`'s centred "same" contract.
    """
    nt, ns, nph = (int(v) for v in bank.kernels.shape[:3])
    kh, kw = int(bank.kernels.shape[-2]), int(bank.kernels.shape[-1])
    if (nt, ns) != (_GABOR_N_THETA, _GABOR_N_SF) or nph != 2:
```

### caller `perception/contour_field.py:406-434` (references `GaborBank`)

```python
    cap = int(0.5 * (1.0 - _FIELD_MIN_INTERIOR_FRAC) * min(int(h), int(w)))
    return max(0, min(raw, cap))












def _get_bank(scale: float, bank: Optional[GaborBank] = None):
    """[U25 C8] The Gabor bank for `scale`; caches the DEFAULT bank only."""
    if bank is not None:
        return bank
    # [BUG-03] Cache Gabor bank by (scale, parameter fingerprint)
    scale_key = (float(scale), _gabor_bank_fingerprint())
    cached = _GABOR_BANK_CACHE.get(scale_key)
    if cached is None:
        cached = GaborBank.build_default(scale=scale)
        _GABOR_BANK_CACHE[scale_key] = cached
    return cached


def v1_responses(
    lum: np.ndarray,
```

### caller `perception/contour_structure.py:7-35` (references `_angle_diff`)

```python
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from scipy.ndimage import maximum_filter

import parameters as P
from core.hashing import (  # noqa: F401
    clamp,
)
from perception.polar import (  # noqa: F401
    _angle_diff,
    _axial_angle_diff,
    _axial_wrap_sf,
    signed_menger,
)


def _local_edge_at(lum, cy, cx):
    """(contrast, polarity, sharpness, orientation) at one pixel."""
    h, w = lum.shape

    def at(y, x):
        return lum[max(0, min(h - 1, y)), max(0, min(w - 1, x))]

    gx = (at(cy, cx + 1) - at(cy, cx - 1)) * 0.5
```

### caller `perception/contour_structure.py:196-224` (references `_angle_diff`)

```python
                    )
                    if dd < best_d:
                        best_d = dd
                        best_idx = k
                if best_d > P.T_JUNCTION_MAX_GAP:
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
                gap_conf = 1.0 - best_d / P.T_JUNCTION_MAX_GAP
                perp_conf = 1.0 - perp_dev / P.T_JUNCTION_MAX_PERP_DEV
                len_conf = min(
                    1.0, top_arc / (2.0 * P.T_JUNCTION_MIN_FOREIGN_ARC)
                )
                confidence = gap_conf * perp_conf * len_conf
                if confidence < P.OCCLUSION_MIN_CONFIDENCE:
                    continue
                contact_pt = (
                    (pt[0] + poly_top[best_idx][0]) / 2.0,
```

### caller `perception/contour_structure.py:544-572` (references `_axial_angle_diff`)

```python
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

```

### caller `perception/interior_field.py:443-471` (references `opponent_channels`)

```python
    `_raw_image` is what `get_luminance` falls back to; the same source gives the colour, and the
    barrier needs it: an isoluminant boundary is invisible to luminance alone (measured: a
    red-on-green disc at equal BT.709 luminance produces `edge.max() = 0.000` from luminance and
    `1.000` once chroma is consulted).
    """
    if observation is None or not bool(getattr(P, "INTERIOR_CHROMA_BARRIER", True)):
        return None
    raw = getattr(observation, "_raw_image", None)
    if raw is None:
        return None
    a = np.asarray(raw)
    if a.ndim != 3 or a.shape[-1] < 3:
        return None
    try:
        from perception.filters import opponent_channels
        opp = opponent_channels(a)
    except Exception:
        return None
    if opp.ndim != 3 or opp.shape[-1] < 3:
        return None
    return np.stack([opp[..., 1], opp[..., 2]], axis=-1)


def interior_field_for(observation: Any = None,
                       luminance: Any = None,
                       chroma: Any = None) -> Optional[Dict[str, np.ndarray]]:
    """Share one interior field per observation, memoised by content hash +
    fingerprint (module-level, bounded). Returns None when no luminance is
    reachable."""
```

### caller `perception/interior_field.py:484-512` (references `luminance_adapt`)

```python
        # the fingerprint it was computed under is still the current one.
        # Without this check the observation cache silently outlived
        # changes to any INTERIOR_* constant that moved enclosure — the
        # cached field was handed back with no parameters verification at
        # all.  Unverifiable -> abstain (the caller keeps its own
        # default), never a stale field.
        fp = getattr(observation, "_interior_field_fingerprint", None)
        if (cached is not None
                and fp is not None
                and fp == interior_fingerprint()):
            return cached
        return None
    arr = np.asarray(lum)
    if arr.ndim == 3:
        from perception.filters import luminance_adapt, opponent_channels
        opp = opponent_channels(arr.astype(np.float32))
        if chroma is None:
            # [M53 / D1] Preserve opponent chroma when an RGB image is passed directly.
            chroma = np.stack([opp[..., 1], opp[..., 2]], axis=-1).astype(np.float32)
        arr = luminance_adapt(opp[..., 0])
    if arr.ndim != 2:
        return cached
    arr = arr.astype(np.float32, copy=False)
    if chroma is None:
        chroma = _chroma_planes(observation)
    else:
        chroma = np.asarray(chroma, dtype=np.float32)
    key = _cache_key(arr)
    if chroma is not None:
```
