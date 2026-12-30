### `mechanisms/contours_ownership/chain_formation.py:1052-1200` — def `continuous_orientations`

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

### `mechanisms/contours_ownership/chain_formation.py:2541-2607` — def `form_chains`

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

### `mechanisms/contours_ownership/chain_polylines.py:571-584` — def `chain_is_closed`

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

### `mechanisms/contours_ownership/chain_polylines.py:587-611` — def `chain_polylines`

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

### `mechanisms/contours_ownership/chain_polylines.py:257-359` — def `order_ring_positions`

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

### `mechanisms/contours_ownership/fragment_ownership.py:572-710` — def `fragment_ownership_records`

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
        from mechanisms.enclosure.interior_field import interior_field_for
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

### `mechanisms/contours_ownership/ownership.py:67-75` — def `ownership_signed`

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

### `mechanisms/contracts/_text.py:557-557` — const `B18_NOISE_FLOOR`

```python
B18_NOISE_FLOOR: float = 0.01
```

### `mechanisms/contracts/_text.py:559-559` — const `B18_SIGMA0`

```python
B18_SIGMA0: float = 0.02         # semisaturation floor
```

### `mechanisms/contracts/_text.py:567-567` — const `B18_SURROUND_RATIO`

```python
B18_SURROUND_RATIO: float = 3.0
```

### `mechanisms/contracts/_text.py:561-561` — const `B18_W_CENTER`

```python
B18_W_CENTER: float = 1.0        # weight of the (theta, sf) cross-channel pool
```

### `mechanisms/contracts/_text.py:563-563` — const `B18_W_SURROUND`

```python
B18_W_SURROUND: float = 1.0      # weight of the spatial surround
```

### `mechanisms/contracts/_text.py:345-345` — const `B1_HIST_CLAMP`

```python
B1_HIST_CLAMP = 0.2
```

### `mechanisms/contracts/_text.py:363-363` — const `B1_NORM_SIGMA`

```python
B1_NORM_SIGMA: float = 0.05
```

### `mechanisms/contracts/_text.py:365-365` — const `B1_NORM_SIGMA_THETA`

```python
B1_NORM_SIGMA_THETA: float = 1.2
```

### `mechanisms/contracts/_text.py:359-359` — const `B1_PHASE_ACROSS_SIGMA`

```python
B1_PHASE_ACROSS_SIGMA: float = 2.0
```

### `mechanisms/contracts/_text.py:349-349` — const `B1_PHASE_R_MIN`

```python
B1_PHASE_R_MIN = 0.1
```

### `mechanisms/contracts/_text.py:551-551` — const `B2_COS_SIGMA_SF`

```python
B2_COS_SIGMA_SF: float = 0.8
```

### `mechanisms/contracts/_text.py:279-279` — const `BETA_F_CHANNEL`

```python
BETA_F_CHANNEL = 0.95
```

### `mechanisms/contracts/_text.py:370-370` — const `BINDER_COMPLETE_POSITION_MAP`

```python
BINDER_COMPLETE_POSITION_MAP = True
```

### `mechanisms/contracts/_text.py:193-193` — const `BO_COLOR_WEIGHT`

```python
BO_COLOR_WEIGHT: float = 0.2
```

### `mechanisms/contracts/_text.py:197-197` — const `BO_CUE_SCALE`

```python
BO_CUE_SCALE: float = 2.0
```

### `mechanisms/contracts/_text.py:189-189` — const `BO_CURVATURE_WEIGHT`

```python
BO_CURVATURE_WEIGHT: float = 0.4
```

### `mechanisms/contracts/_text.py:201-201` — const `BO_FRAGMENT_OWNERSHIP_ENABLED`

```python
BO_FRAGMENT_OWNERSHIP_ENABLED: bool = True
```

### `mechanisms/contracts/_text.py:199-199` — const `BO_GRAVITY_SCALE`

```python
BO_GRAVITY_SCALE: float = 10.0
```

### `mechanisms/contracts/_text.py:195-195` — const `BO_GRAVITY_WEIGHT`

```python
BO_GRAVITY_WEIGHT: float = 0.1
```

### `mechanisms/contracts/_text.py:187-187` — const `BO_RICHNESS_FALLBACK`

```python
BO_RICHNESS_FALLBACK: float = 0.0
```

### `mechanisms/contracts/_text.py:185-185` — const `BO_TEXTURE_BIN_MAX`

```python
BO_TEXTURE_BIN_MAX: float = 9.0
```

### `mechanisms/contracts/_text.py:191-191` — const `BO_TEXTURE_WEIGHT`

```python
BO_TEXTURE_WEIGHT: float = 0.3
```

### `mechanisms/contracts/_text.py:706-706` — const `CHAIN_ANCHOR_OFFSET`

```python
CHAIN_ANCHOR_OFFSET: int = 100_000
```

### `mechanisms/contracts/_text.py:429-429` — const `CHROMATIC_ORIENTED_BANK`

```python
CHROMATIC_ORIENTED_BANK = True
```

### `mechanisms/contracts/_text.py:620-620` — const `COLOR_ACHROMATIC_EPS`

```python
COLOR_ACHROMATIC_EPS: float = 0.02
```

### `mechanisms/contracts/_text.py:600-600` — const `COLOR_BY_BINS`

```python
COLOR_BY_BINS: int = 12
```

### `mechanisms/contracts/_text.py:614-614` — const `COLOR_BY_WEIGHT`

```python
COLOR_BY_WEIGHT: float = 1.8
```

### `mechanisms/contracts/_text.py:414-414` — const `COLOR_CONTRAST_RADIUS`

```python
COLOR_CONTRAST_RADIUS = 3
```

### `mechanisms/contracts/_text.py:604-604` — const `COLOR_HUE_BINS`

```python
COLOR_HUE_BINS: int = 16  # Circular -> range 8.0
```

### `mechanisms/contracts/_text.py:618-618` — const `COLOR_ILLUM_FRAC`

```python
COLOR_ILLUM_FRAC: float = 0.25
```

### `mechanisms/contracts/_text.py:610-610` — const `COLOR_LOG_OPPONENT_ALPHA_LM`

```python
COLOR_LOG_OPPONENT_ALPHA_LM: float = 1.5
```

### `mechanisms/contracts/_text.py:612-612` — const `COLOR_LOG_OPPONENT_ALPHA_S`

```python
COLOR_LOG_OPPONENT_ALPHA_S: float = 2.5 * 1.8  # = 4.5
```

### `mechanisms/contracts/_text.py:596-596` — const `COLOR_LUM_BINS`

```python
COLOR_LUM_BINS: int = 8
```

### `mechanisms/contracts/_text.py:608-608` — const `COLOR_RETINEX_SIGMA_COARSE_RATIO`

```python
COLOR_RETINEX_SIGMA_COARSE_RATIO: float = 4.0 # S channels (coarse detail)
```

### `mechanisms/contracts/_text.py:606-606` — const `COLOR_RETINEX_SIGMA_FINE_RATIO`

```python
COLOR_RETINEX_SIGMA_FINE_RATIO: float = 1.0   # L/M channels (fine detail)
```

### `mechanisms/contracts/_text.py:598-598` — const `COLOR_RG_BINS`

```python
COLOR_RG_BINS: int = 16
```

### `mechanisms/contracts/_text.py:602-602` — const `COLOR_SAT_BINS`

```python
COLOR_SAT_BINS: int = 8
```

### `mechanisms/contracts/_text.py:616-616` — const `COLOR_SAT_SCALE`

```python
COLOR_SAT_SCALE: float = 3.0
```

### `mechanisms/contracts/_text.py:471-471` — const `CONTENT_CELL_ENERGY_FLOOR`

```python
CONTENT_CELL_ENERGY_FLOOR: float = 0.01
```

### `mechanisms/contracts/_text.py:465-465` — const `CONTENT_CELL_ENERGY_FRAC`

```python
CONTENT_CELL_ENERGY_FRAC: float = 0.30
```

### `mechanisms/contracts/_text.py:476-476` — const `CONTENT_KEYPOINT_SEP_PX`

```python
CONTENT_KEYPOINT_SEP_PX: float = 8.0
```

### `mechanisms/contracts/_text.py:478-478` — const `CONTENT_NODE_MAX_PER_KIND`

```python
CONTENT_NODE_MAX_PER_KIND: int = 120
```

### `mechanisms/contracts/_text.py:461-461` — const `CONTENT_WINDOW_ENERGY_FRAC`

```python
CONTENT_WINDOW_ENERGY_FRAC: float = 0.5
```

### `mechanisms/contracts/_text.py:463-463` — const `CONTENT_WINDOW_MAX_PX`

```python
CONTENT_WINDOW_MAX_PX: float = 48.0
```

### `mechanisms/contracts/_text.py:179-179` — const `CONTOUR_CORNER_TURN_FRAC`

```python
CONTOUR_CORNER_TURN_FRAC: float = 0.25      # corner if |turn| > 0.25 * pi
```

### `mechanisms/contracts/_text.py:79-79` — const `CONTOUR_FRAGMENT_KAPPA_CAP`

```python
CONTOUR_FRAGMENT_KAPPA_CAP = 8.0
```

### `mechanisms/contracts/_text.py:77-77` — const `CONTOUR_FRAGMENT_LEN_FRAC`

```python
CONTOUR_FRAGMENT_LEN_FRAC = 0.35
```

### `mechanisms/contracts/_text.py:183-183` — const `CONTOUR_GEOM_BAND_BINS`

```python
CONTOUR_GEOM_BAND_BINS: int = 3             # corners within this many bins of 90 deg use geometry
```

### `mechanisms/contracts/_text.py:175-175` — const `CONTOUR_N_SEQ`

```python
CONTOUR_N_SEQ: int = 20
```

### `mechanisms/contracts/_text.py:177-177` — const `CONTOUR_SEQ_LEVELS`

```python
CONTOUR_SEQ_LEVELS: int = 9                 # odd: zero sits on the centre level
```

### `mechanisms/contracts/_text.py:156-156` — const `CONTOUR_SPINE_MAP`

```python
CONTOUR_SPINE_MAP: bool = os.environ.get("CONTOUR_SPINE_MAP", "1") != "0"
```

### `mechanisms/contracts/_text.py:181-181` — const `CONTOUR_TOTAL_TURN_MAX`

```python
CONTOUR_TOTAL_TURN_MAX: float = 8.0 * math.pi
```

### `mechanisms/contracts/_text.py:710-710` — const `CORNER_ANCHOR_OFFSET`

```python
CORNER_ANCHOR_OFFSET: int = 200_000
```

### `mechanisms/contracts/_text.py:716-716` — const `CORNER_MIN_TURN`

```python
CORNER_MIN_TURN: float = 0.60
```

### `mechanisms/contracts/_text.py:624-624` — const `CURVE_COMPLEX_TEMPLATE_BINS`

```python
CURVE_COMPLEX_TEMPLATE_BINS: int = 8
```

### `mechanisms/contracts/_text.py:269-269` — const `DELTA_CHANNEL_HYST`

```python
DELTA_CHANNEL_HYST = 0.02
```

### `mechanisms/contracts/_text.py:304-304` — const `DENSE_NORMALISER`

```python
DENSE_NORMALISER: str = "local"
```

### `mechanisms/contracts/_text.py:412-412` — const `DIVISIVE_ANISO_POOL_RADIUS`

```python
DIVISIVE_ANISO_POOL_RADIUS = 16.0   # px; NOT DIVISIVE_POOL_RADIUS
```

### `mechanisms/contracts/_text.py:396-396` — const `DIVISIVE_POOL_SIGMA`

```python
DIVISIVE_POOL_SIGMA = 2.0
```

### `mechanisms/contracts/_text.py:392-392` — const `DIVISIVE_SIGMA`

```python
DIVISIVE_SIGMA = 0.1
```

### `mechanisms/contracts/_text.py:410-410` — const `DIVISIVE_SIGMA_SF`

```python
DIVISIVE_SIGMA_SF = 0.8             # log2 spatial-frequency width
```

### `mechanisms/contracts/_text.py:406-406` — const `DIVISIVE_SIGMA_THETA`

```python
DIVISIVE_SIGMA_THETA = 1.2          # orientation pooling width, radians
```

### `mechanisms/contracts/_text.py:400-400` — const `DIVISIVE_W_CROSS`

```python
DIVISIVE_W_CROSS = 0.3
```

### `mechanisms/contracts/_text.py:398-398` — const `DIVISIVE_W_SPATIAL`

```python
DIVISIVE_W_SPATIAL = 0.7
```

### `mechanisms/contracts/_text.py:573-573` — const `ENDSTOP_DOUBLE_RATIO`

```python
ENDSTOP_DOUBLE_RATIO: float = 0.6
```

### `mechanisms/contracts/_text.py:571-571` — const `ENDSTOP_ENERGY_FRAC`

```python
ENDSTOP_ENERGY_FRAC: float = 0.25
```

### `mechanisms/contracts/_text.py:575-575` — const `ENDSTOP_EPS`

```python
ENDSTOP_EPS: float = 1e-6
```

### `mechanisms/contracts/_text.py:569-569` — const `ENDSTOP_FLANK_KAPPA`

```python
ENDSTOP_FLANK_KAPPA: float = 1.5
```

### `mechanisms/contracts/_text.py:577-577` — const `ENDSTOP_NMS_MULT`

```python
ENDSTOP_NMS_MULT: float = 2.0
```

### `mechanisms/contracts/_text.py:579-579` — const `ENDSTOP_RIM_FRAC`

```python
ENDSTOP_RIM_FRAC: float = 1.0
```

### `mechanisms/contracts/_text.py:9-9` — const `EPSILON`

```python
EPSILON = 1e-9
```

### `mechanisms/contracts/_text.py:275-275` — const `ETA_CTX_CHANNEL`

```python
ETA_CTX_CHANNEL = 0.05
```

### `mechanisms/contracts/_text.py:277-277` — const `ETA_FAT_CHANNEL`

```python
ETA_FAT_CHANNEL = 0.05
```

### `mechanisms/contracts/_text.py:136-136` — const `FE_KEYPOINTS`

```python
FE_KEYPOINTS: bool = os.environ.get("FE_KEYPOINTS", "0") != "0"
```

### `mechanisms/contracts/_text.py:138-138` — const `FE_PLACE_LAYER`

```python
FE_PLACE_LAYER: bool = os.environ.get("FE_PLACE_LAYER", "0") != "0"
```

### `mechanisms/contracts/_text.py:733-733` — const `FE_SOFT_CHANNEL_GATE`

```python
FE_SOFT_CHANNEL_GATE: bool = True
```

### `mechanisms/contracts/_text.py:743-743` — const `FE_SOFT_GATE_BAND`

```python
FE_SOFT_GATE_BAND: float = 0.10
```

### `mechanisms/contracts/_text.py:754-754` — const `FE_SOFT_GATE_CENTRE_SHIFT`

```python
FE_SOFT_GATE_CENTRE_SHIFT: float = 0.0
```

### `mechanisms/contracts/_text.py:747-747` — const `FE_SOFT_GATE_NOISE_FLOOR`

```python
FE_SOFT_GATE_NOISE_FLOOR: float = 0.05
```

### `mechanisms/contracts/_text.py:738-738` — const `FE_SOFT_GATE_PERCENTILE`

```python
FE_SOFT_GATE_PERCENTILE: float = 0.95
```

### `mechanisms/contracts/_text.py:133-134` — const `FE_SUBPIXEL_GABOR_ANCHOR`

```python
FE_SUBPIXEL_GABOR_ANCHOR: bool = os.environ.get(
    "FE_SUBPIXEL_GABOR_ANCHOR", "0") != "0"
```

### `mechanisms/contracts/_text.py:723-723` — const `FE_SUBPIXEL_PEAK_POS`

```python
FE_SUBPIXEL_PEAK_POS: bool = False
```

### `mechanisms/contracts/_text.py:367-367` — const `FFT_KERNEL_THRESHOLD`

```python
FFT_KERNEL_THRESHOLD = 31
```

### `mechanisms/contracts/_text.py:331-331` — const `GABOR_ASPECT`

```python
GABOR_ASPECT = 0.5
```

### `mechanisms/contracts/_text.py:351-351` — const `GABOR_COMPLEX_POOL_RF_FRAC`

```python
GABOR_COMPLEX_POOL_RF_FRAC: float = 0.3
```

### `mechanisms/contracts/_text.py:355-355` — const `GABOR_COMPLEX_POOL_SIGMA_THETA`

```python
GABOR_COMPLEX_POOL_SIGMA_THETA: float = 0.0
```

### `mechanisms/contracts/_text.py:333-333` — const `GABOR_KERNEL_MAX`

```python
GABOR_KERNEL_MAX = 113
```

### `mechanisms/contracts/_text.py:335-337` — const `GABOR_KERNEL_SIZE_FROM_MAX_SIGMA`

```python
GABOR_KERNEL_SIZE_FROM_MAX_SIGMA: bool = (
    os.environ.get("GABOR_KERNEL_SIZE_FROM_MAX_SIGMA", "1") == "1"
)
```

### `mechanisms/contracts/_text.py:319-319` — const `GABOR_N_SF`

```python
GABOR_N_SF = 5
```

### `mechanisms/contracts/_text.py:317-317` — const `GABOR_N_THETA`

```python
GABOR_N_THETA = 12
```

### `mechanisms/contracts/_text.py:327-327` — const `GABOR_SF_MAX`

```python
GABOR_SF_MAX = 0.35
```

### `mechanisms/contracts/_text.py:325-325` — const `GABOR_SF_MIN`

```python
GABOR_SF_MIN = 0.06
```

### `mechanisms/contracts/_text.py:329-329` — const `GABOR_SIGMA_X_FRAC`

```python
GABOR_SIGMA_X_FRAC = 0.56
```

### `mechanisms/contracts/_text.py:765-765` — const `GREY_FORM`

```python
GREY_FORM: str = os.environ.get("GREY_FORM", "linear")
```

### `mechanisms/contracts/_text.py:117-117` — const `HIGHER_LENS_ENABLED`

```python
HIGHER_LENS_ENABLED: bool = True
```

### `mechanisms/contracts/_text.py:416-416` — const `ILLUMINANT_TOP_FRAC`

```python
ILLUMINANT_TOP_FRAC = 0.1
```

### `mechanisms/contracts/_text.py:648-648` — const `ILLUSORY_ANGLE_TOL_RAD`

```python
ILLUSORY_ANGLE_TOL_RAD: float = math.pi / 12.0
```

### `mechanisms/contracts/_text.py:650-650` — const `ILLUSORY_MAX_CANDIDATES`

```python
ILLUSORY_MAX_CANDIDATES: int = 1000
```

### `mechanisms/contracts/_text.py:503-503` — const `INTERIOR_PROBE_PX`

```python
INTERIOR_PROBE_PX: float = 3.0
```

### `mechanisms/contracts/_text.py:519-519` — const `JUNCTION_ARM_CLUSTER_TOL`

```python
JUNCTION_ARM_CLUSTER_TOL: float = math.pi / 36.0
```

### `mechanisms/contracts/_text.py:588-588` — const `JUNCTION_COLLINEAR_TOL`

```python
JUNCTION_COLLINEAR_TOL: float = math.pi / 6.0  # radians (30 deg) for T/X collinearity
```

### `mechanisms/contracts/_text.py:122-123` — const `JUNCTION_FAMILY_SPLIT`

```python
JUNCTION_FAMILY_SPLIT: bool = os.environ.get(
    "JUNCTION_FAMILY_SPLIT", "1") != "0"
```

### `mechanisms/contracts/_text.py:592-592` — const `JUNCTION_SATURATION_ARMS`

```python
JUNCTION_SATURATION_ARMS: int = 4              # Arm count where z saturates to 1.0
```

### `mechanisms/contracts/_text.py:590-590` — const `JUNCTION_STAR_TOL`

```python
JUNCTION_STAR_TOL: float = math.pi / 12.0      # radians (15 deg) base tolerance for Star uniformity
```

### `mechanisms/contracts/_text.py:271-271` — const `KAPPA_CHANNEL_THETA`

```python
KAPPA_CHANNEL_THETA = 0.05
```

### `mechanisms/contracts/_text.py:160-160` — const `KAPPA_CONTOUR_CONTINUITY`

```python
KAPPA_CONTOUR_CONTINUITY = 2.0
```

### `mechanisms/contracts/_text.py:281-281` — const `KAPPA_C_CHANNEL`

```python
KAPPA_C_CHANNEL = 0.05
```

### `mechanisms/contracts/_text.py:646-646` — const `KAPPA_ILLUSORY_MAX_GAP`

```python
KAPPA_ILLUSORY_MAX_GAP: float = 6.0
```

### `mechanisms/contracts/_text.py:594-594` — const `KAPPA_JUNCTION_RADIUS`

```python
KAPPA_JUNCTION_RADIUS: float = 2.0
```

### `mechanisms/contracts/_text.py:283-283` — const `KAPPA_R_CHANNEL`

```python
KAPPA_R_CHANNEL = 0.05
```

### `mechanisms/contracts/_text.py:158-158` — const `KAPPA_SURROUND_SUPPRESS`

```python
KAPPA_SURROUND_SUPPRESS = 1.5
```

### `mechanisms/contracts/_text.py:790-790` — const `KP_ANISOTROPY_RATIO`

```python
KP_ANISOTROPY_RATIO: bool = os.environ.get("KP_ANISOTROPY_RATIO", "1") != "0"
```

### `mechanisms/contracts/_text.py:779-780` — const `KP_GRADED_POPULATION`

```python
KP_GRADED_POPULATION: bool = os.environ.get(
    "KP_GRADED_POPULATION", "0") != "0"
```

### `mechanisms/contracts/_text.py:767-768` — const `KP_GRADED_SIMILARITY`

```python
KP_GRADED_SIMILARITY: bool = os.environ.get(
    "KP_GRADED_SIMILARITY", "0") != "0"
```

### `mechanisms/contracts/_text.py:770-770` — const `KP_GRADED_VARIANT`

```python
KP_GRADED_VARIANT: str = os.environ.get("KP_GRADED_VARIANT", "wide")
```

### `mechanisms/contracts/_text.py:792-792` — const `KP_NOISE_FLOOR_K`

```python
KP_NOISE_FLOOR_K: float = float(os.environ.get("KP_NOISE_FLOOR_K", "6.0"))
```

### `mechanisms/contracts/_text.py:800-800` — const `LENS_ANCHOR_RESOLUTION`

```python
LENS_ANCHOR_RESOLUTION: bool = os.environ.get("LENS_ANCHOR_RESOLUTION", "1") != "0"
```

### `mechanisms/contracts/_text.py:798-798` — const `LENS_AREA_FROM_SHAPE`

```python
LENS_AREA_FROM_SHAPE: bool = os.environ.get("LENS_AREA_FROM_SHAPE", "1") != "0"
```

### `mechanisms/contracts/_text.py:547-547` — const `LENS_POOL_NORMALIZE`

```python
LENS_POOL_NORMALIZE: bool = True
```

### `mechanisms/contracts/_text.py:549-549` — const `LENS_POOL_PRIOR_MASS`

```python
LENS_POOL_PRIOR_MASS: float = 1.0
```

### `mechanisms/contracts/_text.py:541-541` — const `LUM_ADAPT_A`

```python
LUM_ADAPT_A: float = 1.0
```

### `mechanisms/contracts/_text.py:538-538` — const `LUM_ADAPT_FRAC`

```python
LUM_ADAPT_FRAC: float = 0.15
```

### `mechanisms/contracts/_text.py:545-545` — const `LUM_ADAPT_L0`

```python
LUM_ADAPT_L0: float = 0.02
```

### `mechanisms/contracts/_text.py:323-323` — const `MAX_M_PREV_SIZE`

```python
MAX_M_PREV_SIZE: int = 50_000
```

### `mechanisms/contracts/_text.py:390-390` — const `MIN_PYRAMID_DIM`

```python
MIN_PYRAMID_DIM = 16
```

### `mechanisms/contracts/_text.py:420-420` — const `OBSERVATION_RETINEX_ON_SPARSE`

```python
OBSERVATION_RETINEX_ON_SPARSE = True
```

### `mechanisms/contracts/_text.py:153-154` — const `ORIENTATION_ANCHOR_FOLLOW_RF_RATIO`

```python
ORIENTATION_ANCHOR_FOLLOW_RF_RATIO: float = float(os.environ.get(
    "ORIENTATION_ANCHOR_FOLLOW_RF_RATIO", "0.5"))
```

### `mechanisms/contracts/_text.py:150-151` — const `ORIENTATION_ANCHOR_RF_FRAC`

```python
ORIENTATION_ANCHOR_RF_FRAC: float = float(os.environ.get(
    "ORIENTATION_ANCHOR_RF_FRAC", "1.5"))
```

### `mechanisms/contracts/_text.py:147-148` — const `ORIENTATION_ANCHOR_WINDOW_FRAC`

```python
ORIENTATION_ANCHOR_WINDOW_FRAC: float = float(os.environ.get(
    "ORIENTATION_ANCHOR_WINDOW_FRAC", "0.625"))
```

### `mechanisms/contracts/_text.py:102-102` — const `ORIENTATION_ANGLE_RELATION_KAPPA`

```python
ORIENTATION_ANGLE_RELATION_KAPPA = 1.0
```

### `mechanisms/contracts/_text.py:100-100` — const `ORIENTATION_ANGLE_RELATION_SIGMA_THETA`

```python
ORIENTATION_ANGLE_RELATION_SIGMA_THETA = math.pi / 12.0
```

### `mechanisms/contracts/_text.py:585-585` — const `ORIENTATION_C50`

```python
ORIENTATION_C50: float = 0.5
```

### `mechanisms/contracts/_text.py:583-583` — const `ORIENTATION_CONTRAST_BINS`

```python
ORIENTATION_CONTRAST_BINS: int = 8
```

### `mechanisms/contracts/_text.py:32-32` — const `ORIENTATION_ELONG_SKIP`

```python
ORIENTATION_ELONG_SKIP = 0.9
```

### `mechanisms/contracts/_text.py:35-35` — const `ORIENTATION_GRADIENT_MIN`

```python
ORIENTATION_GRADIENT_MIN = 0.035
```

### `mechanisms/contracts/_text.py:437-437` — const `ORIENTATION_MIN_RESPONSE`

```python
ORIENTATION_MIN_RESPONSE = 0.02
```

### `mechanisms/contracts/_text.py:435-435` — const `ORIENTATION_N_CONTRAST`

```python
ORIENTATION_N_CONTRAST = 16
```

### `mechanisms/contracts/_text.py:28-28` — const `ORIENTATION_N_ELONG`

```python
ORIENTATION_N_ELONG = 5
```

### `mechanisms/contracts/_text.py:25-25` — const `ORIENTATION_N_THETA`

```python
ORIENTATION_N_THETA = 24
```

### `mechanisms/contracts/_text.py:581-581` — const `ORIENTATION_PHASE_BINS`

```python
ORIENTATION_PHASE_BINS: int = 24
```

### `mechanisms/contracts/_text.py:130-131` — const `ORIENTATION_PIXEL_ANCHORS`

```python
ORIENTATION_PIXEL_ANCHORS: bool = os.environ.get(
    "ORIENTATION_PIXEL_ANCHORS", "1") != "0"
```

### `mechanisms/contracts/_text.py:321-321` — const `ORIENTATION_RICH_MARGINAL_BINS`

```python
ORIENTATION_RICH_MARGINAL_BINS: int = 60
```

### `mechanisms/contracts/_text.py:45-45` — const `ORIENTATION_SEGMENT_ARC_MAX`

```python
ORIENTATION_SEGMENT_ARC_MAX = 32.0
```

### `mechanisms/contracts/_text.py:41-41` — const `ORIENTATION_SEGMENT_MAX_PER_REGION`

```python
ORIENTATION_SEGMENT_MAX_PER_REGION = 8
```

### `mechanisms/contracts/_text.py:39-39` — const `ORIENTATION_SEGMENT_MIN_ARC`

```python
ORIENTATION_SEGMENT_MIN_ARC = 4.0
```

### `mechanisms/contracts/_text.py:49-49` — const `ORIENTATION_SEGMENT_MIN_POLYLINE`

```python
ORIENTATION_SEGMENT_MIN_POLYLINE = 12
```

### `mechanisms/contracts/_text.py:43-43` — const `ORIENTATION_SEGMENT_N_ARC`

```python
ORIENTATION_SEGMENT_N_ARC = 8
```

### `mechanisms/contracts/_text.py:47-47` — const `ORIENTATION_SEGMENT_N_POS`

```python
ORIENTATION_SEGMENT_N_POS = 8
```

### `mechanisms/contracts/_text.py:37-37` — const `ORIENTATION_SEGMENT_TARGET_N`

```python
ORIENTATION_SEGMENT_TARGET_N = 6
```

### `mechanisms/contracts/_text.py:128-128` — const `ORIENTATION_SPINE_EXTRA`

```python
ORIENTATION_SPINE_EXTRA: Tuple[Tuple[str, str], ...] = ()
```

### `mechanisms/contracts/_text.py:125-126` — const `ORIENTATION_SPINE_WIRED`

```python
ORIENTATION_SPINE_WIRED: bool = os.environ.get(
    "ORIENTATION_SPINE_WIRED", "1") != "0"
```

### `mechanisms/contracts/_text.py:701-701` — const `PEAK_ANCHOR_BASE`

```python
PEAK_ANCHOR_BASE: int = 1_000_000_000
```

### `mechanisms/contracts/_text.py:448-448` — const `POLARITY_ON_THRESHOLD`

```python
POLARITY_ON_THRESHOLD = 0.35
```

### `mechanisms/contracts/_text.py:23-23` — const `PRESENCE_EMA_BETA`

```python
PRESENCE_EMA_BETA = 0.9              # presence EMA decay (all lenses)
```

### `mechanisms/contracts/_text.py:388-388` — const `PYRAMID_N_LEVELS`

```python
PYRAMID_N_LEVELS = 4
```

### `mechanisms/contracts/_text.py:264-264` — const `Q_T`

```python
Q_T = 1.0  # Time quantization
```

### `mechanisms/contracts/_text.py:630-630` — const `REGION_SHAPE_AREA_BINS`

```python
REGION_SHAPE_AREA_BINS: int = 8
```

### `mechanisms/contracts/_text.py:632-632` — const `REGION_SHAPE_ASPECT_BINS`

```python
REGION_SHAPE_ASPECT_BINS: int = 8
```

### `mechanisms/contracts/_text.py:626-626` — const `REGION_SHAPE_CURV_BINS`

```python
REGION_SHAPE_CURV_BINS: int = 16
```

### `mechanisms/contracts/_text.py:628-628` — const `REGION_SHAPE_HIST_LEVELS`

```python
REGION_SHAPE_HIST_LEVELS: int = 8
```

### `mechanisms/contracts/_text.py:454-454` — const `RETINAL_CENTER_SIGMA`

```python
RETINAL_CENTER_SIGMA = 1.0
```

### `mechanisms/contracts/_text.py:456-456` — const `RETINAL_SURROUND_MULT`

```python
RETINAL_SURROUND_MULT = 3.0
```

### `mechanisms/contracts/_text.py:273-273` — const `RHO_CHANNEL_TARGET`

```python
RHO_CHANNEL_TARGET = 0.2
```

### `mechanisms/contracts/_text.py:521-521` — const `SETTLE_MAX_ITERS`

```python
SETTLE_MAX_ITERS = 6
```

### `mechanisms/contracts/_text.py:523-523` — const `SETTLE_STABILITY_EPS`

```python
SETTLE_STABILITY_EPS = 0.02
```

### `mechanisms/contracts/_text.py:439-439` — const `SIMPLE_CELL_GAIN`

```python
SIMPLE_CELL_GAIN = 0.8
```

### `mechanisms/contracts/_text.py:441-441` — const `SIMPLE_PHASE_SNR_MIN`

```python
SIMPLE_PHASE_SNR_MIN = 0.4
```

### `mechanisms/contracts/_text.py:443-443` — const `SIMPLE_SNR_FLOOR`

```python
SIMPLE_SNR_FLOOR = 0.1
```

### `mechanisms/contracts/_text.py:526-526` — const `SPATIAL_CELL_MIN`

```python
SPATIAL_CELL_MIN = 4.0
```

### `mechanisms/contracts/_text.py:119-120` — const `SPINE_IDENTITY_UNIFIED`

```python
SPINE_IDENTITY_UNIFIED: bool = os.environ.get(
    "SPINE_IDENTITY_UNIFIED", "1") != "0"
```

### `mechanisms/contracts/_text.py:644-644` — const `SYM_AXIS_UNDEFINED_BIN`

```python
SYM_AXIS_UNDEFINED_BIN: int = 12
```

### `mechanisms/contracts/_text.py:640-640` — const `SYM_FOLD_THRESHOLD`

```python
SYM_FOLD_THRESHOLD: float = 0.80
```

### `mechanisms/contracts/_text.py:642-642` — const `SYM_ISOTROPIC_SPREAD`

```python
SYM_ISOTROPIC_SPREAD: float = 0.05
```

### `mechanisms/contracts/_text.py:636-636` — const `SYM_N_AXES`

```python
SYM_N_AXES: int = 12
```

### `mechanisms/contracts/_text.py:634-634` — const `SYM_RESAMPLE_N`

```python
SYM_RESAMPLE_N: int = 48
```

### `mechanisms/contracts/_text.py:638-638` — const `SYM_TAU`

```python
SYM_TAU: float = 0.20
```

### `mechanisms/contracts/_text.py:432-432` — const `TEXTURE_BOUNDARY_GABOR`

```python
TEXTURE_BOUNDARY_GABOR: bool = True
```

### `mechanisms/contracts/_text.py:459-459` — const `TEXTURE_MIN_WINDOW`

```python
TEXTURE_MIN_WINDOW = 8
```

### `mechanisms/contracts/_text.py:14-14` — const `THETA_ACT_FLOOR`

```python
THETA_ACT_FLOOR = 0.05
```

### `mechanisms/contracts/_text.py:12-12` — const `THETA_ACT_MAX`

```python
THETA_ACT_MAX = 0.9
```

### `mechanisms/contracts/_text.py:267-267` — const `THETA_CHANNEL_BASE_INIT`

```python
THETA_CHANNEL_BASE_INIT = 0.15  # Lowered from 0.5. §2.7 thresholds must
```

### `mechanisms/contracts/_text.py:287-287` — const `THETA_CHANNEL_MAX`

```python
THETA_CHANNEL_MAX = 0.9
```

### `mechanisms/contracts/_text.py:285-285` — const `THETA_CHANNEL_MIN`

```python
THETA_CHANNEL_MIN = 0.05        # Lowered from 0.1. A silent channel's
```

### `mechanisms/contracts/_text.py:167-167` — const `THETA_CONTOUR_EDGE`

```python
THETA_CONTOUR_EDGE: float = 0.15
```

### `mechanisms/contracts/_text.py:165-165` — const `THETA_SURROUND_SUPPRESS`

```python
THETA_SURROUND_SUPPRESS: float = 0.9
```

### `mechanisms/contracts/_text.py:306-306` — const `VIEWGRAPH_DROP_CLASSES`

```python
VIEWGRAPH_DROP_CLASSES: Tuple[str, ...] = ()
```

### `mechanisms/contracts/concept_graph.py:39-269` — class `ConceptGraph`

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

### `mechanisms/contracts/digests.py:20-27` — def `settings_digest`

```python
def settings_digest() -> str:
    """Hash the current values of the declared live production parameters."""
    import mechanisms.contracts._text as P
    import mechanisms.contracts._text as _text

    names = sorted(name for name in vars(_text) if name.isupper() and not name.startswith("_"))
    values = tuple((name, getattr(P, name)) for name in names)
    return hashlib.sha256(repr(values).encode()).hexdigest()
```

### `mechanisms/contracts/digests.py:9-17` — def `source_digest`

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

### `mechanisms/contracts/graph_types.py:18-77` — class `Subgraph`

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

### `mechanisms/contracts/graph_types.py:113-141` — def `anchor_positions_for`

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

### `mechanisms/contracts/graph_types.py:79-111` — def `edge_params_for`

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

### `mechanisms/contracts/hashing.py:166-172` — def `_detection_sort_key`

```python
def _detection_sort_key(d: Detection) -> Tuple[Any, ...]:
    return (
        d.k,
        _node_signature_hash(d.sigma),
        serialize_value(d.alpha),
        d.t,
    )
```

### `mechanisms/contracts/hashing.py:174-180` — def `_node_signature_hash`

```python
def _node_signature_hash(sigma: TypedSignature) -> bytes:
    """§4.13: OPAQUE → serialize_int(hash_value); CANONICAL → hash_128."""
    if sigma.kind == "OPAQUE":
        return serialize_int(sigma.hash_value)
    if sigma.kind == "CANONICAL":
        return hash_128(sigma.serialize())
    raise ValueError(f"Unknown sigma kind: {sigma.kind}")
```

### `mechanisms/contracts/hashing.py:157-158` — def `clamp`

```python
def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))
```

### `mechanisms/contracts/hashing.py:112-123` — def `hash_64`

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

### `mechanisms/contracts/hashing.py:125-133` — def `hash_64_signed`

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

### `mechanisms/contracts/hashing.py:54-62` — def `serialize_bytes`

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

### `mechanisms/contracts/hashing.py:34-52` — def `serialize_float`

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

### `mechanisms/contracts/hashing.py:18-32` — def `serialize_int`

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

### `mechanisms/contracts/hashing.py:78-85` — def `serialize_set`

```python
def serialize_set(elems: List[bytes]) -> bytes:
    """Length-prefixed, order-independent set serialization.

    Elements are sorted lexicographically before joining, so set iteration
    order does not affect the output. Length-prefixed for the same
    ambiguity-elimination reason as serialize_tuple.
    """
    return serialize_int(len(elems)) + b"".join(sorted(elems))
```

### `mechanisms/contracts/hashing.py:64-76` — def `serialize_tuple`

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

### `mechanisms/contracts/hashing.py:87-110` — def `serialize_value`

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

### `mechanisms/contracts/junction_families.py:2-2` — const `JUNCTION_FAMILY_EXTENSIONS`

```python
JUNCTION_FAMILY_EXTENSIONS = ("L", "Arrow")
```

### `mechanisms/contracts/place_key.py:66-67` — def `is_place_lens`

```python
def is_place_lens(lens: str) -> bool:
    return str(lens) in place_lenses()
```

### `mechanisms/contracts/place_key.py:57-63` — def `place_layer_on`

```python
def place_layer_on() -> bool:
    """The dark flag."""
    try:
        import mechanisms.contracts._text as P
    except ImportError:
        return False
    return bool(getattr(P, "FE_PLACE_LAYER", False))
```

### `mechanisms/contracts/place_key.py:94-107` — def `salted_sig_hash`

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

### `mechanisms/contracts/place_key.py:115-127` — def `sig_hash_of`

```python
def sig_hash_of(det: Any) -> bytes:
    """The salted signature hash for a DETECTION (the one call sites should use).

    Every place that builds a `(lens, hash)` pair -- a mint, a lookup, a
    presence set, an onset table -- must agree, or a salted node gets an
    unsalted twin that nothing can find.  Measured: salting only the mint sites
    made the graph LOSE its Orientation/Texture/Color/Boundary nodes entirely
    (657 -> 496), because every downstream lookup was still unsalted.
    """
    from mechanisms.contracts.hashing import _node_signature_hash
    lens = getattr(det, "k", "")
    return salted_sig_hash(lens, _node_signature_hash(getattr(det, "sigma", None)),
                           getattr(det, "alpha", None))
```

### `mechanisms/contracts/population.py:46-67` — class `PopAxis`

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

### `mechanisms/contracts/population.py:195-215` — def `mixture_bins`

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

### `mechanisms/contracts/population.py:122-157` — def `population_centre_bins`

```python
def population_centre_bins(vec: Sequence[float], axis: PopAxis) -> float:
    """The CONTINUOUS bin position a tuning bump is centred at, recovered
    from its activity vector.

    The inverse of `soft_bump_bins`: a bump centred at a fractional bin
    position has its activity distribution's centre at that same
    fractional position.  This is what lets a reader address a population
    WITHOUT going through the quantiser -- and therefore without the
    quantiser's bin-edge jumps.

    For a circular axis the centre is the CIRCULAR mean of the activity
    weighted by the angle, so a bump straddling the wrap point still
    reports its true centre.
    """
    n = axis.n_bins
    if len(vec) != n or n == 0:
        return 0.0
    if axis.circular:
        s = 0.0
        c = 0.0
        for j, a in enumerate(vec):
            ang = 2.0 * math.pi * j / n
            s += a * math.sin(ang)
            c += a * math.cos(ang)
        if abs(s) < 1e-15 and abs(c) < 1e-15:
            return 0.0
        frac = (math.atan2(s, c) / (2.0 * math.pi)) % 1.0
        return frac * n
    total = 0.0
    acc = 0.0
    for j, a in enumerate(vec):
        acc += j * a
        total += a
    if total <= 0.0:
        return 0.0
    return acc / total
```

### `mechanisms/contracts/population.py:78-93` — def `soft_bump_bins`

```python
def soft_bump_bins(center_bins: float, axis: PopAxis) -> Tuple[float, ...]:
    """A normalised tuning bump centred at `center_bins` (a continuous bin index).

    Deterministic Gaussian profile; circular axes wrap. Returns an L1-normalised
    tuple of length `axis.n_bins`.
    """
    n = axis.n_bins
    s = axis.sigma_bins
    act = []
    for j in range(n):
        d = _wrapped_bin_distance(j - center_bins, n, axis.circular)
        act.append(math.exp(-0.5 * (d / s) ** 2))
    total = sum(act)
    if total <= 0.0:
        return tuple(1.0 / n for _ in range(n))
    return tuple(a / total for a in act)
```

### `mechanisms/contracts/population.py:96-119` — def `soft_bump_from_value`

```python
def soft_bump_from_value(value: float, lo: float, hi: float,
                         axis: PopAxis) -> Tuple[float, ...]:
    """A normalised tuning bump for a CONTINUOUS value in [lo, hi], centred at
    the sub-bin position (value - lo) / (hi - lo) * n_bins.

    This is the graded companion of `population_for_bins`: the same axis, but
    centred on the pre-quantization value so the activity vector carries the
    sub-bin information the coarse bin throws away (the representation thesis:
    keep the full vector on the detection, bins as index only).
    """
    span = hi - lo
    if span <= 0.0:
        center = 0.0
    else:
        if not axis.circular:
            value = min(max(float(value), float(lo)), float(hi))
        # [M38 / F7] THE BUMP LANDS ON A NEURON, NEVER PAST THE LAST ONE.  A linear axis maps its
        # span onto its n neurons (`t * (n - 1)`), so `hi` centres on neuron n-1 exactly and no
        # value can centre past it; the old `t * n` put `hi` a whole neuron outside the axis and
        # collapsed the top interval onto the last neuron.  A circular axis has no last neuron and
        # keeps `t * n`.
        n = float(axis.n_bins if axis.circular else max(0, axis.n_bins - 1))
        center = (float(value) - float(lo)) / span * n
    return soft_bump_bins(center, axis)
```

### `mechanisms/contracts/quantize.py:13-13` — const `_MAX_BINS`

```python
_MAX_BINS = 20  # Generic cap for signature quantization
```

### `mechanisms/contracts/quantize.py:93-96` — def `_aang`

```python
def _aang(a: float, b: float) -> float:
    """Undirected angle difference in [0, pi/2] (orientations are axial)."""
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)
```

### `mechanisms/contracts/quantize.py:113-133` — def `_opens_toward`

```python
def _opens_toward(det, vec, n_theta: int) -> bool:
    """Does this EndStopped terminator face along `vec`?

    [AUDIT #7 FIX] `ends` (D1 slot 2): 0 = both flanks empty (short bar/dot,
    directionless -> accept), 1 = open toward -a, 2 = open toward +a, where
    a = the bar's long axis = (-sin th, cos th) in (x, y).
    """
    if len(det.sigma.quantized) < 3:
        return True
    # [O2] The ENDSTOPPED OPEN SIDE, by name.
    ends = int(slot_value(det.sigma, "ENDSTOPPED", "ends",
                           default=0.0))
    if ends == 0:
        return True
    # [O2] The terminator THETA, by name.
    # ENDSTOPPED uses a round quantizer with bin q at q * pi / n_theta and
    # the bar axis is (cos(th), sin(th)) (no half-bin shift, no +pi/2).
    th = slot_value(det.sigma, "ENDSTOPPED", "theta",
                    default=0.0) * math.pi / n_theta
    a = (math.cos(th), math.sin(th))  # +a in (x, y)
    return (ends == 2) == ((a[0] * vec[0] + a[1] * vec[1]) > 0)
```

### `mechanisms/contracts/quantize.py:87-90` — def `_q_linear_safe`

```python
def _q_linear_safe(v: float, n_bins: int, lo: float, hi: float) -> int:
    """Wrapper for q_linear that enforces half-open [lo, hi) contract."""
    v = max(lo, min(hi, float(v)))
    return int(min(n_bins - 1, max(0, q_linear(v, n_bins, lo, hi))))
```

### `mechanisms/contracts/quantize.py:69-84` — def `_q_signed`

```python
def _q_signed(value: float, max_bins: int = 8) -> int:
    """Quantize a signed value in [-1, 1] into [0, max_bins - 1].

    Values outside [-1, 1] are clamped. The mapping is (v + 1) / 2 * max_bins,
    floored, and capped at max_bins - 1. Deterministic.
    """
    if not math.isfinite(value):
        raise ValueError(f"cannot quantize non-finite value: {value}")
    if max_bins <= 0:
        raise ValueError(f"max_bins must be positive, got {max_bins}")
    v = max(-1.0, min(1.0, value))
    norm = (v + 1.0) * 0.5
    q = int(math.floor(norm * max_bins))
    if q >= max_bins:
        return max_bins - 1
    return q
```

### `mechanisms/contracts/quantize.py:52-66` — def `_q_unsigned`

```python
def _q_unsigned(value: float, step: float, max_bins: int = _MAX_BINS) -> int:
    """Quantize a non-negative scalar into [0, max_bins].

    Deterministic: floor of value / step, clamped to [0, max_bins].
    Raises on non-finite input. Raises on non-positive step.
    """
    if step <= 0.0:
        raise ValueError(f"quantize step must be positive, got {step}")
    if not math.isfinite(value):
        raise ValueError(f"cannot quantize non-finite value: {value}")
    v = max(0.0, value)
    q = int(math.floor(v / step))
    if q > max_bins:
        return max_bins
    return q
```

### `mechanisms/contracts/quantize.py:102-110` — def `carrier_to_tangent`

```python
def carrier_to_tangent(theta_rad: float) -> float:
    """Return the bar tangent for an orientation theta.

    Verified against perception/filters.py:_gabor_kernel: channel `it` responds
    to a bar at exactly `it * pi / n_theta` in image coordinates, so the bank
    theta IS the bar tangent. The old +pi/2 rotation was a 90-degree error;
    this identity alias is kept for callers that still import the name.
    """
    return float(theta_rad) % math.pi
```

### `mechanisms/contracts/quantize.py:16-49` — def `q_linear`

```python
def q_linear(value: float, n_bins: int, lo: float = 0.0, hi: float = 1.0) -> int:
    """[C-ARITY.1 / C1] Canonical quantizer. Quantize value into
    [0, n_bins-1] over [lo, hi].

    Deterministic: floor of normalized value, clamped to [0, n_bins-1].
    Bin k means value in [lo + k*(hi-lo)/n_bins, lo + (k+1)*(hi-lo)/n_bins).

    [V9 Track 2] Prerequisite for the arity work: C-ARITY.2 (Contour
    curvature-profile slots) and C-ARITY.3 (ObjectShape symmetry/aspect/
    identity histogram) both quantize through this function.

    Scope note on the other two wrappers, so nobody "unifies" them by
    mistake:
      * `_q_unsigned` / `_q_signed` below already reproduce the drafts'
        bodies line-for-line (verified), so they are NOT rewritten here --
        rewriting them is a no-op with a fingerprint risk and zero gain.
      * `_q_arc_len` already derives its step from
        P.ORIENTATION_SEGMENT_ARC_MAX / P.ORIENTATION_SEGMENT_N_ARC
        (:325-327). The draft's B.26a calls that rewrite a behaviour
        change and gates it; measured, it is arithmetically identical on
        every input domain (only the exception type on +/-inf differs).
        Left alone -- it is already canonical and the arity work does not
        need it.
    """
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}")
    if not math.isfinite(value):
        raise ValueError(f"cannot quantize non-finite value: {value}")
    if hi <= lo:
        raise ValueError(f"hi must be > lo, got lo={lo}, hi={hi}")
    v = max(lo, min(hi, value))
    norm = (v - lo) / (hi - lo)
    q = int(math.floor(norm * n_bins))
    return min(n_bins - 1, max(0, q))
```

### `mechanisms/contracts/registries.py:35-35` — const `ABSENT`

```python
ABSENT: float = -1.0e9
```

### `mechanisms/contracts/registries.py:294-344` — const `CIRCULAR_CYCLE_LENGTHS`

```python
CIRCULAR_CYCLE_LENGTHS: Dict[str, Dict[int, int]] = {
    "ORIENTATION": {0: 24},
    "ORIENTATION_SEGMENT": {0: 24},
    # [v32 CONTENT TIER] theta slot of the anchor-stripped Orientation.
    "ORIENTATION_CONTENT": {0: 24},
    # [PHASE B] futurework3.md B.5–B.7. CONTOUR/JUNCTION cycle is
    # ORIENTATION_N_THETA (24); mirrored here for the same layering
    # reason as the ORIENTATION entry above.
    "CONTOUR": {1: 24},
    # [Stage 3] ContourFragment slot 1 is the polar angle (24-cycle -> range 12).
    "CONTOUR_FRAGMENT": {1: 24},
    # [Stage A2 / A5c] CONTOUR_PEAK: slot 0 runs 0..11 (contour_peak.py
    # theta_idx %12) -> cycle 12, range 6; slot 4 runs 0..3 (phase_bin %4)
    # -> cycle 4, range 2. Cycle must equal the emitted bin count, or the
    # wrap never fires and adjacent bins score maximally far apart.
    "CONTOUR_PEAK": {0: 12, 4: 4},
    # [A5] PEAK_CHAIN: slot 1 is the circular-mean member-theta bin. 12
    # bins over a 24-cycle odometer: the range is 6.0 per the N/2
    # convention, and the emitted bin index is taken mod 12.
    "PEAK_CHAIN": {1: 12},
    "JUNCTION": {1: 24},
    "ENDSTOPPED": {0: 24},
    "ENDSTOPPED_CONTENT": {0: 24},
    # [singular points] CORNER slot 1 is the corner-bisector orientation over a
    # 12-cycle (range 6.0 under the N/2 convention).
    "CORNER": {1: 12},
    "CORNER_CONTENT": {1: 12},
    "ORIENTATION_GABOR": {0: 12, 2: 24},
    "ORIENTATION_GABOR_CONTENT": {0: 12},
    "MOTION_POPULATION": {11: 8, 12: 8},
    "MOTION_CONTENT": {0: 8, 1: 8},
    "TEXTURE_BOUNDARY": {1: 24},
    "TEXTURE_BOUNDARY_CONTENT": {0: 24},
    "COLOR_BOUNDARY": {1: 24},
    "COLOR_BOUNDARY_CONTENT": {0: 24},
    "COLOR": {4: 16},
    "COLOR_CONTENT": {0: 16},
    "COLOR_LEGACY_CONTENT": {0: 16},
    "SURFACE_PATCH": {2: 16},
    "SURFACE_PATCH_CONTENT": {2: 16},
    "REGION_SHAPE": {19: 12},
    "ILLUSORY_CONTOUR": {0: 24},
    "ILLUSORY_CONTOUR_CONTENT": {0: 24},
    # [U30] The 8 canonical physical edge-categories: bearing (axial over pi),
    # gap-angle (axial) and polar_angle (24 over 2pi) define 12-/12-/24-cycles.
    "EDGE_PROXIMITY": {1: 12},
    "EDGE_CONTINUITY": {1: 12},
    "EDGE_CONTAINMENT": {1: 24},
    # [aIT Holistic Shape] slot 3 sym_axis is a 12-cycle (12 = undefined),
    # same convention as REGION_SHAPE slot 19.
}
```

### `mechanisms/contracts/registries.py:46-292` — const `CONSTITUTIONAL_RANGES`

```python
CONSTITUTIONAL_RANGES: dict[str, tuple[int, ...]] = {
    # --- Lens classes (§2.2) ---
    # Boundary, collapsed form: Ch 0 = circularity (10 bins), Ch 1 =
    # boundary complexity (10 bins). Emitted by the Boundary lens when the
    # observation exposes NO per-entity shape channels (symbolic envs), where
    # same-shape entities deliberately share one pattern node.
    "BOUNDARY": (10, 10),
    # Boundary, anchored form: [Arm C / ANCHOR-IN-SIGNATURE FIX] Arity-3:
    # (circularity_range, complexity_range, anchor_range). The anchor
    # component is a CATEGORICAL discriminator; its range is 0.0. In the
    # sum-form similarity (total_diff / sum(ranges)), a nonzero anchor
    # difference saturates total_diff → clamps to 0.0 for cross-anchor pairs;
    # same-anchor pairs contribute 0 on this slot, preserving graded shape
    # similarity on slots 0/1 exactly as before. Emitted by the Boundary lens
    # when the observation DOES expose shape channels (Observation2D/3D).
    "BOUNDARY_ANCHORED": (10, 10, 0.0),
    # B.8 Color: Opponent channels (Lum, RG, BY, Sat, Hue).
    "COLOR": (8.0, 16.0, 12.0, 8.0, 8.0),
    "COLOR_LEGACY": (12.0, 12.0, 12.0),
    "COLOR_CONTENT": (8.0, 8.0),
    "COLOR_LEGACY_CONTENT": (8.0, 8.0),
    # Motion: speed (20 bins), 3D direction (8 bins/axis)
    "MOTION": (20, 8, 8, 8),
    # Onset: age-since-onset normalized (20 bins)
    "ONSET": (20,),
    # Polarity: single categorical slot, 3 classes (OFF/balanced/ON).
    # Value is the draft's declared 3.0; no pair of classes can differ
    # by 3.0 (max diff 2), noted for the first POLARITY matching
    # calibration (register section 39).
    "POLARITY": (3.0,),
    # [Option (b)] Polarized orientation: the single-region ORIENTATION
    # slots (theta bin, elongation bin, 4x4 position class) plus the
    # 3-class polarity slot. Ranges mirror ORIENTATION_N_THETA = 24 and
    # ORIENTATION_N_ELONG = 4. NOTE: the adjacent "ORIENTATION" entry
    # still reads (12, 4, 0.0) and the same class also carries arity-6
    # GABOR_RESPONSE signatures -- pre-existing, recorded, not changed.
    "ORIENTATION_POL": (24, 4, 16.0, 3.0),
    # Position: Object-centric relative dx, relative dy, elevation
    # (16 bins per axis — fallback ladder refinement for layout resolution)
    "POSITION": (16, 16, 16),
    # RelativePosition: position relative to macro envelope centroid,
    # normalized by envelope extent. 16 bins per axis (fallback ladder:
    # 10 bins measured too coarse for layout discrimination). View-stable.
    "RELATIVE_POSITION": (16, 16),
    # Size: Ch 0 = radial scale (10 bins), Ch 1 = inertia aspect ratio / roundness (10 bins)
    "SIZE": (10, 10),
    # Texture: Ch 0 = surface roughness (10 bins), Ch 1 = directional isotropy (10 bins)
    "TEXTURE": (10, 10),
    # --- Binder classes (§2.3) ---
    "TOPOLOGY": (4, 20, 20, 20, 20),
    "DEGREE": (10,),
    "EDGE": (10,),
    "CONTACT": (10,),
    "CO_MOTION": (10,),
    "CONTRAST": (10,),
    "PERIODICITY": (20, 20),
    "PERSISTENCE": (10,),
    # --- Structure binder classes ---
    "STRUCTURE": (4, 4, 4, 4, 4, 4, 4, 4),
    # --- Order-2 binder classes (§2.3) ---
    "SEQUENCE": (20, 1, 1, 1, 1, 1, 1, 1, 1),
    # [v8] ORIENTATION signature (arity 3).
    # Slot 0 (angle): circular; range = N_theta / 2 = 12.
    # Slot 1 (elongation): N_ELONG - 1 = 4.
    # Slot 2 (anchor trunk): 0.0 categorical discriminator.
    # NOTE: hard-coded to mirror parameters.ORIENTATION_N_THETA and
    # parameters.ORIENTATION_N_ELONG; primitives.py does not import
    # parameters.py for layering reasons.
    "ORIENTATION": (12, 4, 0.0),
    # [v9] ORIENTATION_SEGMENT signature (arity 4).
    # Slot 0 (theta): circular; range = N_theta / 2 = 12.
    # Slot 1 (arc_len): ORIENTATION_SEGMENT_N_ARC - 1 = 7.
    # Slot 2 (chain_id): 0.0 categorical discriminator.
    # Slot 3 (chain_pos): ORIENTATION_SEGMENT_N_POS - 1 = 7.
    "ORIENTATION_SEGMENT": (12, 7, 0.0, 7),
    # [v32 CONTENT TIER] Position-invariant content classes. Registered
    # here (primitives) rather than parameters.py because parameters.py
    # does not import these dicts — primitives does not import parameters
    # for layering reasons, so the registries must live in primitives.
    # Content signatures are the anchor-stripped forms produced by
    # content.content_signature().
    # BOUNDARY_CONTENT: quantized[:2] of BOUNDARY/BOUNDARY_ANCHORED.
    "BOUNDARY_CONTENT": (10.0, 10.0),
    # ORIENTATION_CONTENT: (theta, e_b). Slot 0 circular; slot 1 elongation.
    "ORIENTATION_CONTENT": (12.0, 5.0),
        # --- [PHASE B] higher-lens classes (futurework3.md B.5–B.10) ---
    # Values mirror parameters.py for layering reasons (primitives does
    # not import parameters): ORIENTATION_N_THETA = 24,
    # COLOR_QUANT_BINS = 12.
    #
    # A CIRCULAR slot's range must be exactly N/2 (see the
    # CIRCULAR_CYCLE_LENGTHS note below): the wrap-around formula
    # min(d, N-d) caps that slot's contribution at N/2, so a larger
    # range would under-penalize opposite angles.
    #
    # [B6 FIX v2 / ROUND 10 C] BorderOwnership: PER-FRAGMENT signed direction.
    # Arity 4: (arc_pos_bin, signed_dir_bin, curvature_bin, strength_bin).
    # Slot 1 is a SIGNED LINEAR scalar, NOT circular: + means the owner (figure)
    # is on the LEFT of the fragment's TRAVEL direction, magnitude is the
    # confidence, near zero is ambiguous. Slot 2 is signed linear too; no slot
    # is circular. One detection is emitted per oriented edge fragment (a chain
    # member), so a boundary is a field of fragments. The population axis for
    # slot 1 is therefore linear (see POPULATION_AXES derivation below), and
    # every reader uses the same signed convention.
    "BORDER_OWNERSHIP": (8.0, 8.0, 8.0, 8.0),
    # [Stage 3] ContourFragment: Pasupathy & Connor object-centred polar
    # fragment. Arity 4: (kappa_bin 0..8, theta_bin 0..23 circular, r_bin 0..7,
    # tangent_vs_radial_bin 0..7). Slot 1 is the polar angle on a 24-cycle, so
    # its range is 24/2 = 12.0 under the N/2 convention (registered in
    # CIRCULAR_CYCLE_LENGTHS below).
    "CONTOUR_FRAGMENT": (9.0, 12.0, 8.0, 8.0),
    # [B5] Contour: arity 27 (7 base slots + 20 curvature sequence).
    #   0 length_bin, 1 mean_theta_bin (circular on 24 -> range 12),
    #   2 circ_var_bin (dispersion), 3 closure_bin,
    #   4 total_abs_turn_bin, 5 corner_count_bin,
    #   6 chirality_bin (net signed turn / 2pi),
    #   7..26 canonical signed curvature sequence (CONTOUR_N_SEQ = 20 bins, range 8.0).
    "CONTOUR": (8.0, 12.0, 8.0, 2.0, 8.0, 8.0, 8.0) + (8.0,) * 20,
    # [Stage A2] CONTOUR_PEAK: a peak of the continuous V1/V2 integration field
    # (perception/contour_field.py), NOT a shock segment. Arity 8:
    #   0 theta_bin              circular, 12 bins over [0, pi)
    #   1 sf_bin                 graded, 5 bins
    #   2 signed_curvature_bin   graded, 8 bins, clipped to +-0.6
    #   3 bend_angle_bin         graded, 8 bins, clipped to 1.5
    #   4 phase_bin              circular, 4 bins
    #   5 end_stop_flag          binary
    #   6 integration_strength_bin graded, 8 bins, clipped to 20
    #   7 coherence_bin          graded, 8 bins, clipped to 0.15
    # Bin edges are fixed in perception/contour_peak.py and documented there.
    # Circular slots obey the N/2 convention: range[slot] == cycle/2, AND the
    # cycle equals the emitter's bin count (contour_peak.py: theta_idx %12,
    # phase_bin %4) so the wrap actually fires. A cycle larger than the bin
    # count never wraps and makes adjacent bins maximally far apart.
    #   slot 0: theta_bin, contour_peak.py theta_idx in [0,11] -> cycle 12, range 6
    #   slot 4: phase_bin, contour_peak.py phase_bin in [0,3] -> cycle 4, range 2
    "CONTOUR_PEAK": (6.0, 4.0, 7.0, 7.0, 2.0, 1.0, 7.0, 7.0),
    # [A5] PEAK_CHAIN, arity 6. A chain of CONTOUR_PEAK detections grouped by
    # perception/chain_formation.form_chains (proximity + axial orientation +
    # end-stop clearance). Slots:
    #   0 n_peaks_bin          graded, 0..15
    #   1 mean_theta_bin       circular over 12 (see N/2 note below)
    #   2 theta_var_bin        graded, 0..7
    #   3 closure_bin          binary
    #   4 curvature_summary_bin graded, 0..7
    #   5 length_bin           graded, 0..7
    # Bin edges are fixed in lenses/chain_lens.py.
    "PEAK_CHAIN": (15.0, 6.0, 7.0, 1.0, 7.0, 7.0),
    "CONTOUR_CONTENT": (8.0, 2.0, 8.0, 8.0, 8.0),
    # B.7+B21 Junction, arity 19:
    #   0-7 as B7 (degree, ref_theta, topo, spread, gap_0..3)
    #   8  arm_support: mean #oriented segments per arm, capped (linear 8)
    #   9  arm_sharp_mean, 10 arm_sharp_min: doubled-angle resultant of the arm's
    #      segment tangents (8 bins). Only meaningful when arm_support > 1.
    #   11-18 pairwise arm-angle counts over (0, pi], 8 bins of 22.5 deg, capped at 7.
    "JUNCTION": (6.0, 12.0, 7.0, 8.0, 8.0, 8.0, 8.0, 8.0,
                 8.0, 8.0, 8.0,
                 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0),
    # Content: rotation-invariant. degree, topo, spread, arm_sharp_mean,
    # pair histogram. (arm_sharp_min and ref_theta are dropped: ref_theta is
    # already 0 for symmetric topologies, and min is a duplicate of mean.)
    "JUNCTION_CONTENT": (6.0, 7.0, 8.0, 8.0,
                         8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0),
    # B12 Surface: (shape, lum, hue, sat, tex, grad_mag, grad_side), arity 7.
    # Slot 2 (hue) is circular on 16 -> range 8.0.
    "SURFACE_PATCH": (8.0,) * 7,
    "SURFACE_PATCH_CONTENT": (8.0,) * 6,
    # B.8/B13 CurveComplex: arity 24.
    # 0 n_contours, 1 n_junctions, 2 extent, 3 closure, 4-11 signed spatial bins,
    # 12-23 V4 template population.
    "CURVE_COMPLEX": (8.0,) * 44,
    "CURVE_COMPLEX_CONTENT": (8.0,) * 42,
    # B14+B22 RegionShape: arity 21 (was 18).
    # 0-15 curvature histogram, 16 area, 17 elongation,
    # 18 sym_score (8 bins), 19 sym_axis (circular 12 -> 6.0),
    # 20 sym_fold (k-1, 0..5).
    "REGION_SHAPE": (8.0,) * 18 + (8.0, 6.0, 6.0),
    "REGION_SHAPE_CONTENT": (8.0,) * 18 + (6.0,),
    # B.9/B15 Part: arity 23.
    # 0 n_complexes, 1-8 spatial layout, 9-20 V4 templates (12), 21 hue (circ 16 -> 8.0), 22 sat.
    # B.10/B16 ObjectShape: arity 33 (was 37/17).
    # 0-7 boundary sym, 8-15 part sym, 16 n_parts, 17-24 ring presence, 25-32 ring template.
    # B17 Illusory Contour: V2 modal completion. Arity 3.
    # 0: orientation_bin (circular 24 -> 12.0)
    # 1: length_bin (linear 8, gap distance normalized)
    # 2: strength_bin (linear 8, completion confidence)
    "ILLUSORY_CONTOUR": (12.0, 8.0, 8.0),
    "ILLUSORY_CONTOUR_CONTENT": (12.0,),
    # [D1] End-Stopped (Hypercomplex): line terminations and short bars/dots.
    # (theta_bin, sf_bin, ends_bin, strength_bin).
    "ENDSTOPPED": (12.0, 8.0, 3.0, 8.0),
    "ENDSTOPPED_CONTENT": (12.0, 8.0),
    # [FIGURE-GROUND / singular points] CORNER: a boundary vertex where the
    # tangent turns sharply, derived from the CONTINUOUS FIELD's chain relations
    # (lenses/corner_lens.py reads PEAK_CHAIN member order and the
    # member peak positions), NOT from the dead shock graph. One typed node per
    # local turn-angle extremum. Arity 4:
    #   0 turn_mag_bin    graded, |signed turn| over [0, pi] -> 0..7
    #   1 orient_bin      circular, corner-bisector orientation over [0, pi),
    #                     cycle 12 -> range 6.0 (N/2 convention)
    #   2 prom_bin        graded, local prominence (|turn| - max neighbour
    #                     |turn|) over [0, pi/2] -> 0..7
    #   3 scale_bin       graded, corner arm length / (8 * extraction_scale)
    "CORNER": (8.0, 6.0, 8.0, 8.0),
    "CORNER_CONTENT": (8.0, 6.0, 8.0),
    # [B3a/b] ORIENTATION_GABOR: (theta, sf, phase, contrast, elong, simple_flag, asym)
    # [Pass 17.2] phase slot (slot 2) holds a 0..23 bin (ORIENTATION_PHASE_BINS
    # = 24): range must be N/2 = 12.0 under the circular convention, and slot 2
    # must be listed in CIRCULAR_CYCLE_LENGTHS, or cross-image simple-cell
    # similarity collapses to exp(-400) ~ 0.
    "ORIENTATION_GABOR": (6.0, 4.0, 12.0, 15.0, 4.0, 1.0, 8.0),
    "ORIENTATION_GABOR_CONTENT": (6.0, 4.0),
    # [B11] Motion Population & Content. Arity 16, matching the emitter
    # (lenses/base.py motion emitter). Slots: 0-7 dir_bins (8-way energy
    # fraction, linear 8), 8 coherence, 9 speed, 10 transparency,
    # 11 dir1 / 12 dir2 (circular 8 -> range 4.0), 13 div / 14 curl
    # (signed 8), 15 shear (8). The registry previously carried only the
    # first 13 slots, so every emitted 16-slot motion signature failed the
    # arity length guard and silently scored 0.0.
    "MOTION_POPULATION": (8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0,
                          8.0, 4.0, 4.0, 8.0, 8.0, 8.0),
    "MOTION_CONTENT": (4.0, 4.0, 8.0),
    # [B20] Texture-Defined Boundary
    "TEXTURE_BOUNDARY": (8.0, 12.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0),
    "TEXTURE_BOUNDARY_CONTENT": (12.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0),
    # [M57 / B3.3] THE COLOUR BOUNDARY, the sibling role the texture boundary used to
    # absorb: the same eight-slot layout (arc, the circular direction of the colour step,
    # the log scale ratio, the opponent-contrast drop, the opponent-vector distance, the
    # luminance distance and the two flank concentrations), measured on the OPPONENT
    # planes.  It exists so that a colour-only boundary has somewhere to be emitted that is
    # not "a texture boundary with a colour measurement inside it".
    "COLOR_BOUNDARY": (8.0, 12.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0),
    "COLOR_BOUNDARY_CONTENT": (12.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0),
    # [U30] The 8 canonical physical edge-categories (see _u30_inventory.md).
    "EDGE_PROXIMITY": (6.0, 6.0, 4.0),
    "EDGE_CONTINUITY": (4.0, 6.0, 3.0, 2.0),
    "EDGE_CONTAINMENT": (5.0, 12.0, 4.0, 1.0, 2.0),
    "EDGE_OCCLUSION": (4.0, 4.0, 1.0, 2.0),
    "EDGE_JUNCTION": (math.pi / 2.0, 6.0, 5.0),
    "EDGE_SURFACE": (math.pi, 1.0, math.pi / 2.0, 1.0),
    "EDGE_SHAPE": (1.0, 4.0, 2.0),
    "EDGE_MATERIAL": (1.0, 1.0, 1.0),
    # [aIT Holistic Shape] Arity 6 — global boundary-shape summary emitted by
    # HolisticShapeLens, from the same polyline_shape_descriptor as RegionShape:
    # 0 area_bin (8.0), 1 elong_bin (8.0), 2 sym_score_bin (8.0),
    # 3 sym_axis (circular 12 -> 6.0, 12 = undefined),
    # 4 fold (0..5), 5 curvature-histogram summary bin (8.0).
}
```

### `mechanisms/contracts/registries.py:1508-1508` — const `GABOR_NSF`

```python
GABOR_NSF: int = _GABOR_NSF
```

### `mechanisms/contracts/registries.py:1506-1506` — const `GABOR_NT`

```python
GABOR_NT: int = _GABOR_NT
```

### `mechanisms/contracts/registries.py:442-486` — const `POPULATION_AXES`

```python
POPULATION_AXES: Dict[str, Tuple[PopAxis, ...]] = {
    # The CONTOUR_PEAK and PEAK_CHAIN layouts are declared BELOW, next to
    # their comments: the end-stop magnitude and the closure axes are
    # appended to them, and keeping each class' layout in one place is what
    # makes the append visible.
    # PEAK_CHAIN: an ensemble. The orientation axis holds the DISTRIBUTION of
    # member orientations (a break-stable mixture), not the circular mean, so a
    # chain is described by its spread of evidence and not one collapsed number.
    "PEAK_CHAIN": (
        PopAxis("theta_dist", 12, circular=True,
                sigma_bins=float(P.POP_ORIENTATION_SIGMA_BINS)),
        PopAxis("curvature", 8, circular=False),
        PopAxis("length", 8, circular=False),
        # [P2] THE CLOSURE, AS A 0/1 ACTIVITY.  Closure is TOPOLOGICAL, not
        # a gradient: the chain either returns to its start or it does not,
        # and there is no continuous quantity between the two answers (a
        # "slightly open" chain is still open).  The axis therefore carries
        # TWO levels -- closed and open -- and the activity is the bump on
        # the level the chain actually has.  Two closed chains overlap at
        # 1.0, a closed and an open chain at 0.0, which is the whole
        # statement the relation makes.
        #
        # The axis is APPENDED, so the writer side's existing vectors keep
        # their positions: until the writer fills this axis, the comparison
        # SKIPS it (core.population.aligned_population_similarity), so the
        # graded comparison of the class keeps working.
        PopAxis("closure", 2, circular=False),
    ),
    # CONTOUR_PEAK: the field peak. The axes are in the WRITER's slot order
    # (theta, sf, curvature, bend, phase, endstop, strength, coherence), the
    # same order as the quantized bins. Slot 5's index is the end-stop FLAG;
    # the graded axis on that position carries the continuous end-stop
    # MAGNITUDE, whose flag is its lookup key.
    "CONTOUR_PEAK": (
        PopAxis("theta", 12, circular=True,
                sigma_bins=float(P.POP_ORIENTATION_SIGMA_BINS)),
        PopAxis("sf", 5, circular=False),
        PopAxis("curvature", 8, circular=False),
        PopAxis("bend", 8, circular=False),
        PopAxis("phase", 4, circular=True),
        PopAxis("endstop", 8, circular=False),
        PopAxis("strength", 8, circular=False),
        PopAxis("coherence", 8, circular=False),
    ),
}
```
