### `contracts/population.py:122-157` — def `population_centre_bins`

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

### `contracts/population.py:78-93` — def `soft_bump_bins`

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

### `contracts/population.py:96-119` — def `soft_bump_from_value`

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

### `contracts/quantize.py:13-13` — const `_MAX_BINS`

```python
_MAX_BINS = 20  # Generic cap for signature quantization
```

### `contracts/quantize.py:93-96` — def `_aang`

```python
def _aang(a: float, b: float) -> float:
    """Undirected angle difference in [0, pi/2] (orientations are axial)."""
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)
```

### `contracts/quantize.py:113-133` — def `_opens_toward`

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

### `contracts/quantize.py:87-90` — def `_q_linear_safe`

```python
def _q_linear_safe(v: float, n_bins: int, lo: float, hi: float) -> int:
    """Wrapper for q_linear that enforces half-open [lo, hi) contract."""
    v = max(lo, min(hi, float(v)))
    return int(min(n_bins - 1, max(0, q_linear(v, n_bins, lo, hi))))
```

### `contracts/quantize.py:69-84` — def `_q_signed`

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

### `contracts/quantize.py:52-66` — def `_q_unsigned`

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

### `contracts/quantize.py:102-110` — def `carrier_to_tangent`

```python
def carrier_to_tangent(theta_rad: float) -> float:
    """Return the bar tangent for an orientation theta.

    Verified against fixed_features/filters.py:_gabor_kernel: channel `it` responds
    to a bar at exactly `it * pi / n_theta` in image coordinates, so the bank
    theta IS the bar tangent. The old +pi/2 rotation was a 90-degree error;
    this identity alias is kept for callers that still import the name.
    """
    return float(theta_rad) % math.pi
```

### `contracts/quantize.py:16-49` — def `q_linear`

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

### `contracts/registries.py:35-35` — const `ABSENT`

```python
ABSENT: float = -1.0e9
```

### `contracts/registries.py:298-348` — const `CIRCULAR_CYCLE_LENGTHS`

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

### `contracts/registries.py:46-296` — const `CONSTITUTIONAL_RANGES`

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
    # Arity 6: (arc_pos_bin, signed_dir_bin, curvature_bin, strength_bin,
    # owner_nx_bin, owner_ny_bin).  [B5] the owner-direction unit vector
    # (slots 4-5, appended by the emitter long ago) is now REGISTERED like
    # every other slot: registry, population layout and axes all declare
    # the same six slots the emitter quantises.
    # Slot 1 is a SIGNED LINEAR scalar, NOT circular: + means the owner (figure)
    # is on the LEFT of the fragment's TRAVEL direction, magnitude is the
    # confidence, near zero is ambiguous. Slot 2 is signed linear too; no slot
    # is circular. One detection is emitted per oriented edge fragment (a chain
    # member), so a boundary is a field of fragments. The population axis for
    # slot 1 is therefore linear (see POPULATION_AXES derivation below), and
    # every reader uses the same signed convention.
    "BORDER_OWNERSHIP": (8.0, 8.0, 8.0, 8.0, 8.0, 8.0),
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
    # Bin edges are fixed in fixed_features/chain_lens.py.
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
    # (fixed_features/corner_lens.py reads PEAK_CHAIN member order and the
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

### `contracts/registries.py:1517-1517` — const `GABOR_NSF`

```python
GABOR_NSF: int = _GABOR_NSF
```

### `contracts/registries.py:1515-1515` — const `GABOR_NT`

```python
GABOR_NT: int = _GABOR_NT
```

### `contracts/registries.py:446-490` — const `POPULATION_AXES`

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

### `contracts/registries.py:681-963` — const `POPULATION_SLOTS`

```python
POPULATION_SLOTS: Dict[str, Tuple[SlotSpec, ...]] = {
    # CORNER (corner_lens.py): the turn magnitude, the bisector orientation
    # (12 bins, axial), the turn prominence and the arm length fraction.
    "CORNER": (
        _slot("turn", "radians", 0.0, math.pi, 8),
        _slot("orient", "radians", 0.0, math.pi, 12, circular=True),
        _slot("prominence", "radians", 0.0, 0.5 * math.pi, 8),
        _slot("arm", "fraction_of_full_arm", 0.0, 1.0, 8),
    ),
    # CONTOUR_FRAGMENT (perception/polar.py): the signed curvature (asinh
    # compressed, 9 LEVELS with zero at the middle level), the polar angle
    # (24, circular over 2pi), the normalised radius and the tangent-vs-
    # radial angle.
    "CONTOUR_FRAGMENT": (
        _slot("kappa", "asinh_curvature", -1.0, 1.0, 9,
              quantiser="signed_centered"),
        _slot("theta", "radians", 0.0, 2.0 * math.pi, 24, circular=True,
              quantiser="round"),
        _slot("r", "radius_fraction", 0.0, 1.0, 8),
        _slot("tangent_vs_radial", "radians", 0.0, 0.5 * math.pi, 8),
    ),
    # COLOR (lenses/base.py): the RETINEX-OPPONENT measurements -- the
    # luminance component, the two opponent differences (r-g and b-y), the
    # saturation and the hue.  [O1] The class had a graded layout
    # (POPULATION_AXES) but NO unit table, so a reader could not ask for a
    # slot by name and the Surface emitter read the colour's bins by
    # position across a class boundary.  The spans and bin counts are the
    # ones the emitter already used (parameters.COLOR_*_BINS).
    "COLOR": (
        _slot("lum", "retinex_luminance", -1.0, 1.0, 8),
        _slot("rg", "red_green_opponent", -1.0, 1.0, 16),
        _slot("by", "blue_yellow_opponent", -1.0, 1.0, 12),
        _slot("sat", "saturation_level", 0.0, 1.0, 8),
        _slot("hue", "radians", 0.0, 2.0 * math.pi, 16, circular=True),
    ),
    # POLARITY (lenses/base.py): the SIGNED polarity (the mean/rms of the
    # even Gabor channel), continuous over [-1, 1]. The class' single slot is
    # a 3-class categorical today; the graded code carries the signed value.
    # The bin is the LOOKUP KEY (the class), the graded axis the measurement.
    "POLARITY": (
        _slot("signed", "signed_polarity", -1.0, 1.0, 8,
              quantiser="lookup_key", keys=(0.0, 1.0, 2.0)),
    ),
    # ENDSTOPPED (fixed_features/derived_base.py): the terminator orientation (24,
    # circular over pi), the scale index (the emitter bins the INDEX over
    # [0, nsf - 1]; the graded axis carries the same fraction of the range),
    # the OPEN-SIDE (signed: -1 open toward -a, +1 open toward +a, 0 no end;
    # its bin is the 3-class LOOKUP KEY) and the end-stop strength.
    "ENDSTOPPED": (
        _slot("theta", "radians", 0.0, math.pi, 24, circular=True,
              quantiser="round"),
        _slot("sf", "scale_index_fraction", 0.0, 1.0, 8),
        _slot("ends", "signed_open_side", -1.0, 1.0, 3,
              quantiser="lookup_key", keys=(0.0, 1.0, 2.0)),
        _slot("strength", "endstop_strength", 0.0, 1.0, 8),
    ),
    # BORDER_OWNERSHIP (fixed_features/v2.py, the fragment path): the arc position,
    # the SIGNED ownership direction, the signed curvature, the strength and
    # [B5] the owner-direction unit vector (sign(signed) * left-normal), whose
    # components occupy slots 4-5 -- declared here so the graded population
    # and the axes carry the same six measurements the bins quantise.
    "BORDER_OWNERSHIP": (
        _slot("arc", "arc_fraction", 0.0, 1.0, 8),
        _slot("signed_dir", "signed_direction", -1.0, 1.0, 8),
        _slot("curvature", "signed_curvature", -1.0, 1.0, 8),
        _slot("strength", "confidence", 0.0, 1.0, 8),
        _slot("owner_nx", "owner_direction_x", -1.0, 1.0, 8),
        _slot("owner_ny", "owner_direction_y", -1.0, 1.0, 8),
    ),
    # TEXTURE_BOUNDARY (fixed_features/v2.py, the FIELD arm -- the live one): the
    # arc position, the AXIAL orientation difference (24, circular over pi),
    # the log-scale-factor difference, the OPPONENT-CONTRAST DROP (the slot
    # the old layout mislabelled "log2_energy" over a [0, 3] span, while the
    # emitter measures a contrast drop in [0, 1]), the opponent-vector
    # distance, the luminance distance and the two flank concentrations.
    "TEXTURE_BOUNDARY": (
        _slot("arc_pos", "arc_fraction", 0.0, 1.0, 8),
        _slot("dtheta", "radians", 0.0, math.pi, 24, circular=True,
              quantiser="round"),
        _slot("dlogsf", "log2_scale_factor_ratio", -1.5, 1.5, 8),
        _slot("d_contrast", "opponent_contrast_drop", 0.0, 1.0, 8),
        _slot("d_ori", "opponent_vector_distance", 0.0, 1.0, 8),
        _slot("lum_dist", "luminance_distance", 0.0, 0.5, 8),
        _slot("conc_a", "opponent_concentration", 0.0, 1.0, 8),
        _slot("conc_b", "opponent_concentration", 0.0, 1.0, 8),
    ),
    # COLOR_BOUNDARY (fixed_features/v2.py): the OPPONENT-COLOUR sibling of TEXTURE_BOUNDARY, with
    # the same eight slots in the same units.  Every one of them is a colour measurement --
    # the direction and size of the opponent step across the boundary, the contrast drop,
    # the luminance distance and the two flanks' chromatic concentration -- so the class is
    # "a boundary between two colours" and nothing else.
    "COLOR_BOUNDARY": (
        _slot("arc_pos", "arc_fraction", 0.0, 1.0, 8),
        _slot("dtheta", "radians", 0.0, math.pi, 24, circular=True,
              quantiser="round"),
        _slot("dlogsf", "log2_scale_factor_ratio", -1.5, 1.5, 8),
        _slot("d_contrast", "opponent_contrast_drop", 0.0, 1.0, 8),
        _slot("d_ori", "opponent_vector_distance", 0.0, 1.0, 8),
        _slot("lum_dist", "luminance_distance", 0.0, 0.5, 8),
        _slot("conc_a", "opponent_concentration", 0.0, 1.0, 8),
        _slot("conc_b", "opponent_concentration", 0.0, 1.0, 8),
    ),
    # SURFACE_PATCH (fixed_features/v4.py): the shape (the curvature-variance
    # fraction), the luminance LEVEL, the hue (16, circular over 2pi), the
    # saturation LEVEL, the texture richness, the gradient magnitude (the
    # ownership field's strength) and the gradient side (its signed
    # direction).  The lum/hue/sat slots carry the SOURCE detection's own
    # level: their bin is that level's index and their graded axis is that
    # level's axis, so the two readings name the same level.
    "SURFACE_PATCH": (
        _slot("shape", "curvature_variance_fraction", 0.0, 1.0, 8),
        _slot("lum", "luminance_level", 0.0, 1.0, 8),
        _slot("hue", "radians", 0.0, 2.0 * math.pi, 16, circular=True),
        _slot("sat", "saturation_level", 0.0, 1.0, 8),
        _slot("tex", "texture_richness", 0.0, 1.0, 8),
        _slot("grad_mag", "ownership_strength", 0.0, 1.0, 8),
        _slot("grad_side", "signed_direction", 0.0, 1.0, 8),
    ),
    # JUNCTION (fixed_features/v2.py): the degree (the arm count), the reference
    # orientation, the topology class, the NORMALISED gap spread, the four
    # arm gaps IN RADIANS, the arm support (the mean number of oriented
    # segments per arm), the arm sharpness (mean and min, both a doubled-
    # angle resultant in [0, 1]) and the eight pairwise arm-angle COUNTS.
    "JUNCTION": (
        _slot("degree", "arm_count", 0.0, 6.0, 6),
        _slot("ref_theta", "radians", 0.0, 2.0 * math.pi, 24, circular=True),
        _slot("topo", "topology_class", 0.0, 8.0, 8),
        _slot("spread", "normalised_gap_spread", 0.0, 1.0, 8),
        _slot("gap0", "radians", 0.0, 2.0 * math.pi, 8),
        _slot("gap1", "radians", 0.0, 2.0 * math.pi, 8),
        _slot("gap2", "radians", 0.0, 2.0 * math.pi, 8),
        _slot("gap3", "radians", 0.0, 2.0 * math.pi, 8),
        _slot("arm_support", "segments_per_arm", 0.0, 7.0, 8),
        _slot("arm_sharp_mean", "fraction", 0.0, 1.0, 8),
        _slot("arm_sharp_min", "fraction", 0.0, 1.0, 8),
        _slot("arm_angle0", "pair_count", 0.0, 8.0, 8),
        _slot("arm_angle1", "pair_count", 0.0, 8.0, 8),
        _slot("arm_angle2", "pair_count", 0.0, 8.0, 8),
        _slot("arm_angle3", "pair_count", 0.0, 8.0, 8),
        _slot("arm_angle4", "pair_count", 0.0, 8.0, 8),
        _slot("arm_angle5", "pair_count", 0.0, 8.0, 8),
        _slot("arm_angle6", "pair_count", 0.0, 8.0, 8),
        _slot("arm_angle7", "pair_count", 0.0, 8.0, 8),
    ),
    # CONTOUR (fixed_features/v2.py, derived_common._contour_slots): the arc length
    # (in members), the mean AXIAL orientation (24, circular over pi), the
    # circular variance, the closure flag, the total turn (log compressed),
    # the corner count, the chirality (signed) and the 20-bin canonical
    # signed curvature sequence (9 LEVELS -- the level count is the axis' bin
    # count; the constitutional range of 8.0 is a RANGE, not a bin count,
    # and deriving the axis from it aliased the top level).
    "CONTOUR": (
        _slot("length", "member_count", 0.0, 32.0, 8),
        _slot("mean_theta", "radians", 0.0, math.pi, 24, circular=True),
        _slot("circ_var", "fraction", 0.0, 1.0, 8),
        _slot("closure", "flag", 0.0, 1.0, 2),
        _slot("total_turn", "fraction", 0.0, 1.0, 8),
        _slot("corner_count", "count", 0.0, 8.0, 8),
        _slot("chirality", "signed_turn_over_2pi", -1.0, 1.0, 8),
    ) + tuple(_slot(f"curv{i}", "signed_log_curvature", -1.0, 1.0, 9,
                    quantiser="signed_log") for i in range(20)),
    # ORIENTATION_POL (lenses/base.py): the polarised single-region
    # orientation. Slot 0 is an AXIAL orientation, but the class' registered
    # range (24) does NOT follow the N/2 circular convention and the class
    # has no CIRCULAR_CYCLE_LENGTHS entry -- so the bins path reads it as a
    # LINEAR quantity. A circular axis here would need a registry change
    # (the range and the cycle), which is out of scope, so the graded axis
    # is declared LINEAR: the same reading the bins path uses, with the
    # sub-bin position the bin rounds off kept.
    # Slot 1 is the elongation (5 levels, the emitter's own count), slot 2
    # the 4x4 position class (16), and slot 3 the POLARITY: the 3-class
    # categorical is the LOOKUP KEY, the SIGNED value is the measurement
    # (the same contract as the POLARITY class).
    "ORIENTATION_POL": (
        _slot("theta", "radians", 0.0, math.pi, 24),
        _slot("elong", "fraction", 0.0, 1.0, 5),
        _slot("anchor", "position_class", 0.0, 16.0, 16),
        _slot("polarity", "signed_polarity", -1.0, 1.0, 8,
              quantiser="lookup_key", keys=(0.0, 1.0, 2.0)),
    ),
    # REGION_SHAPE (fixed_features/v4.py, B14 + B22): the 16 curvature-histogram
    # slots (each the square-root of the normalised arc mass in that turn
    # bin, quantised to 8 levels), the area (the log10 of the region's area
    # as a fraction of the image), the elongation (the eigenvalue ratio,
    # normalised), the symmetry score, the symmetry AXIS (the axis angle in
    # radians over the 12 registered axes) and the fold count.
    "REGION_SHAPE": (
    ) + tuple(_slot(f"curv{i}", "sqrt_curvature_mass", 0.0, 1.0, 8)
             for i in range(16)) + (
        _slot("area", "log10_area_fraction", -6.0, 0.0, 8),
        _slot("elong", "elongation_fraction", 0.0, 1.0, 8),
        _slot("sym", "symmetry_score", 0.0, 1.0, 8),
        _slot("axis", "radians", 0.0, math.pi, 12, circular=True,
              quantiser="round"),
        _slot("fold", "fold_count", 0.0, 6.0, 6),
    ),
    # CURVE_COMPLEX (fixed_features/v4.py, B.8): the contour count, the junction
    # count, the spatial extent (the normalised span), the closure (the mean
    # closure flag), the eight curvature-template ENERGIES (each normalised
    # to [-1, 1] over the bundle's strongest template) and the twelve
    # curvature-template POPULATIONS (the softmax weight of each template).
    "CURVE_COMPLEX": (
        _slot("n_contours", "count", 0.0, 8.0, 8),
        _slot("n_junctions", "count", 0.0, 8.0, 8),
        _slot("extent", "extent_fraction", 0.0, 1.0, 8),
        _slot("closure", "closure_fraction", 0.0, 1.0, 8),
    ) + tuple(_slot(f"template{i}", "template_energy", -1.0, 1.0, 8)
             for i in range(8)) + tuple(
        _slot(f"shape{i}", "template_population", 0.0, 1.0, 8)
        for i in range(12)) + tuple(
        # [PART 1 / BOUNDARY'S SPATIAL SIGNATURE] the boundary's curvature
        # AS A FUNCTION OF ARC LENGTH, composed from the member Contours'
        # own 20 signed_log_curvature levels: the per-slot extreme across
        # the bundle's members (max by |curvature|), preserving arc order
        # from arc start to arc end. The child stays OUT of the matcher;
        # the part carries the child's spatial signature.
        _slot(f"arc_curv{i}", "signed_log_curvature", -1.0, 1.0, 9,
              quantiser="signed_log")
        for i in range(20)),
    # ILLUSORY_CONTOUR (fixed_features/v4.py, B17): the completed orientation (the
    # axial angle in radians), the gap length as a FRACTION of the maximum
    # illusory gap, and the completion strength.
    "ILLUSORY_CONTOUR": (
        _slot("theta", "radians", 0.0, math.pi, 24, circular=True),
        _slot("length", "length_fraction", 0.0, 1.0, 8),
        _slot("strength", "completion_strength", 0.0, 1.0, 8),
    ),
    # [U30] The 8 canonical physical edge-categories (see _u30_inventory.md).
    # OCCLUSION relation: 0 = depth order, 1 = figural separation with no depth difference.
    # MATERIAL carries only the two chromatic border members.
    "EDGE_PROXIMITY": (
        _slot("distance", "spacings", 0.0, 8.0, 8),
        _slot("bearing", "radians_axial", 0.0, math.pi, 12, circular=True),
        _slot("scale_ratio", "log2_ratio", -2.0, 2.0, 8),
    ),
    "EDGE_CONTINUITY": (
        _slot("gap", "spacings", 0.0, 4.0, 8),
        _slot("turn_angle", "radians", -0.5 * math.pi, 0.5 * math.pi, 12,
              circular=True),
        _slot("perp_offset", "spacings", 0.0, 3.0, 8),
        _slot("curv_agree", "agreement", -1.0, 1.0, 8),
    ),
    "EDGE_CONTAINMENT": (
        _slot("rel_dist", "wavelengths", 0.0, 5.0, 8),
        _slot("polar_angle", "radians", 0.0, 2.0 * math.pi, 24, circular=True,
              quantiser="round"),
        _slot("scale_ratio", "log2_ratio", -2.0, 2.0, 8),
        _slot("ownership_strength", "fraction_of_max", 0.0, 1.0, 8),
        _slot("side", "sign", -1.0, 1.0, 2,
              quantiser="lookup_key", keys=(-1.0, 1.0)),
    ),
    "EDGE_OCCLUSION": (
        _slot("depth_diff", "rank_units", 0.0, 4.0, 8),
        _slot("source_cue", "cue_id", 0.0, 3.0, 4,
              quantiser="lookup_key", keys=(0.0, 1.0, 2.0, 3.0)),
        _slot("strength", "fraction_of_max", 0.0, 1.0, 8),
        _slot("relation", "kind", 0.0, 1.0, 2,
              quantiser="lookup_key", keys=(0.0, 1.0)),
    ),
    "EDGE_JUNCTION": (
        _slot("angle_delta", "radians_axial", 0.0, 0.5 * math.pi, 12),
        _slot("topo_class", "junction_type", 0.0, 6.0, 7,
              quantiser="lookup_key", keys=(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)),
        _slot("arm_count", "arms", 2.0, 7.0, 6),
    ),
    "EDGE_SURFACE": (
        _slot("normal_angle", "radians", 0.0, math.pi, 12),
        _slot("material_diff", "fraction_of_max", 0.0, 1.0, 8),
        _slot("slant_diff", "radians_axial", 0.0, 0.5 * math.pi, 8),
        _slot("motion_kin", "fraction_of_max", 0.0, 1.0, 8),
    ),
    "EDGE_SHAPE": (
        _slot("sym_score", "fraction_of_max", 0.0, 1.0, 8),
        _slot("radial_ratio", "log2_ratio", -2.0, 2.0, 8),
        _slot("curvature", "asinh_curvature", -1.0, 1.0, 9,
              quantiser="signed_centered"),
    ),
    "EDGE_MATERIAL": (
        _slot("chrom_diff", "fraction_of_max", 0.0, 1.0, 8),
        _slot("lum_diff", "fraction_of_max", 0.0, 1.0, 8),
        _slot("tex_diff", "fraction_of_max", 0.0, 1.0, 8),
    ),
}
```

### `contracts/registries.py:1868-1868` — const `SLOT_WEIGHT_PRIORS`

```python
SLOT_WEIGHT_PRIORS: Dict[str, Tuple[float, ...]] = {}
```

### `contracts/registries.py:363-411` — def `_verify_circular_ranges`

```python
def _verify_circular_ranges(ranges: dict, cycles: dict, enforce_classes: set) -> None:
    """Verifies the N/2 circular range convention.
    Raises RuntimeError for classes in `enforce_classes`.
    Issues a warning for other classes that violate the convention.
    """
    for _cls, _cycles in cycles.items():
        _ranges = ranges.get(_cls)
        if _ranges is None:
            if _cls in enforce_classes:
                raise RuntimeError(
                    f"CIRCULAR_CYCLE_LENGTHS lists {_cls} but it is missing "
                    f"from CONSTITUTIONAL_RANGES"
                )
            continue

        for _slot_idx, _cycle_len in _cycles.items():
            if _slot_idx >= len(_ranges):
                if _cls in enforce_classes:
                    raise RuntimeError(
                        f"CIRCULAR_CYCLE_LENGTHS[{_cls}][{_slot_idx}] out of bounds "
                        f"for arity {len(_ranges)}"
                    )
                continue

            _actual_range = _ranges[_slot_idx]
            if _is_radian_period_class(_cls):
                # Radian-period convention: range spans one full period.
                if _actual_range == _cycle_len:
                    continue
                msg = (
                    f"Radian-period convention violated: {_cls} slot {_slot_idx} "
                    f"has cycle {_cycle_len} but range {_actual_range}. "
                    f"Expected cycle == range (one full period)."
                )
                if _cls in enforce_classes:
                    raise RuntimeError(msg)
                warnings.warn(f"{msg} (Legacy class, not enforced at boot)")
                continue
            _expected_range = _cycle_len / 2.0
            if _actual_range != _expected_range:
                msg = (
                    f"Circular range convention violated: {_cls} slot {_slot_idx} "
                    f"has cycle {_cycle_len} but range {_actual_range}. "
                    f"Expected N/2 = {_expected_range}."
                )
                if _cls in enforce_classes:
                    raise RuntimeError(msg)
                else:
                    warnings.warn(f"{msg} (Legacy class, not enforced at boot)")
```

### `contracts/registries.py:1350-1352` — def `b1_class_name`

```python
def b1_class_name(nt: int, nsf: int) -> str:
    """Canonical identifier for B1 hypercolumn population schema."""
    return f"ORIENTATION_RICH_{nt}_{nsf}"
```

### `contracts/registries.py:1423-1473` — def `b1_slot_layout`

```python
def b1_slot_layout(nt: int, nsf: int) -> Tuple[Tuple[str, float, float, Optional[float], str], ...]:
    """The unit table of ORIENTATION_RICH_{nt}_{nsf}:
    (name, lo, hi, period, weight_block).

    The order IS the slot order.  The weight BLOCK names the group a slot
    belongs to; fixed_features/rich.py turns a block into a weight (the weights
    are the writer's business, the layout is the registry's), so the two
    cannot drift apart.
    """
    out: List[Tuple[str, float, float, Optional[float], str]] = [
        (n, lo, hi, p, "base") for (n, lo, hi, p) in B1_BASE_SLOTS]
    for prefix in ("hist", "on_hist", "off_hist"):
        for k in range(nt * nsf):
            out.append((f"{prefix}_{k}", 0.0, 1.0, None, "hist"))
    out.append(("phase_R", 0.0, 1.0, None, "phase"))
    out.append(("phase_skew", 0.0, 1.0, None, "phase"))
    for n in B1_PHASE_DIFF_SLOTS:
        out.append((n, -math.pi, math.pi, 2 * math.pi, "phase"))
    for n in B1_PHASE_R_SLOTS:
        out.append((n, 0.0, 1.0, None, "phase"))
    for n in B1_ONOFF_PHASE_DIFF_SLOTS:
        out.append((n, -math.pi, math.pi, 2 * math.pi, "phase"))
    out.append(("surround_theta", 0.0, math.pi, math.pi, "surround"))
    out.append(("surround_theta_conc", 0.0, 1.0, None, "surround"))
    out.append(("surround_logsf_mean", -5.0, 0.0, None, "surround"))
    out.append(("surround_logsf_std", 0.0, 2.0, None, "surround"))
    out.append(("surround_on_mean", 0.0, 1.0, None, "surround"))
    out.append(("surround_off_mean", 0.0, 1.0, None, "surround"))
    for k in range(nt * 2):
        out.append((f"surround_hist_{k}", 0.0, 1.0, None, "surround"))
    for q in range(4):
        for k in range(nt * 3):
            out.append((f"sp_hist_{q}_{k}", 0.0, 1.0, None, "sp_hist"))
        out.append((f"sp_theta_rel_{q}", -math.pi / 2, math.pi / 2, math.pi,
                    "sp_nonhist"))
        out.append((f"sp_nonempty_{q}", 0.0, 1.0, None, "sp_nonhist"))
        out.append((f"sp_R_{q}", 0.0, 1.0, None, "sp_nonhist"))
        out.append((f"sp_dtheta_{q}", -math.pi / 2, math.pi / 2, math.pi,
                    "sp_nonhist"))
        out.append((f"sp_dlogsf_{q}", -1.0, 1.0, None, "sp_nonhist"))
    for n in ("sp_phase_diff_01", "sp_phase_diff_23",
              "sp_phase_diff_02", "sp_phase_diff_13"):
        out.append((n, -math.pi, math.pi, 2 * math.pi, "q_phase_diff"))
    for n in ("sp_theta_diff_01", "sp_theta_diff_23"):
        out.append((n, -math.pi / 2, math.pi / 2, math.pi, "q_theta_diff"))
    out.append(("on_dtheta", -math.pi / 2, math.pi / 2, math.pi, "onoff_subbin"))
    out.append(("on_dlogsf", -1.0, 1.0, None, "onoff_subbin"))
    out.append(("off_dtheta", -math.pi / 2, math.pi / 2, math.pi, "onoff_subbin"))
    out.append(("off_dlogsf", -1.0, 1.0, None, "onoff_subbin"))
    out.append(("sf_curvature", -1.0, 1.0, None, "sf_curv"))
    return tuple(out)
```

### `contracts/registries.py:1354-1356` — def `b4_class_name`

```python
def b4_class_name(nt: int, nsf: int) -> str:
    """Canonical identifier for B4 second-order texture schema."""
    return f"TEXTURE_RICH_{nt}_{nsf}"
```

### `contracts/registries.py:1320-1322` — def `get_population_axes`

```python
def get_population_axes(class_name: str) -> Optional[Tuple[PopAxis, ...]]:
    """The declared population layout for a class, or None (bins only)."""
    return POPULATION_AXES.get(class_name)
```

### `contracts/registries.py:38-43` — def `is_absent`

```python
def is_absent(value: Any) -> bool:
    """True when a slot carries the ABSENT marker (no measurement)."""
    try:
        return float(value) == ABSENT
    except (TypeError, ValueError):
        return False
```

### `contracts/registries.py:1134-1139` — def `population_axis`

```python
def population_axis(class_name: str, axis_name: str) -> Optional[PopAxis]:
    """ONE axis of a class, by NAME (None when the class declares none)."""
    for ax in POPULATION_AXES.get(class_name) or ():
        if ax.name == axis_name:
            return ax
    return None
```

### `contracts/registries.py:1078-1094` — def `population_for_bins`

```python
def population_for_bins(class_name: str,
                        bins: Sequence[float]) -> Tuple[Tuple[float, ...], ...]:
    """The graded population of one node from its quantized bins: one soft
    tuning bump per registered axis, centred at the bin index. Returns () when
    the class has no registered population or the arity disagrees, so the
    signature falls back to the bins path in similarity (never a silent drop).

    THIS IS THE FALLBACK, not the graded code: it can only echo the bin, so
    it adds NO sub-bin information. A class that declares a layout in
    POPULATION_SLOTS must build its population with
    `population_from_values` instead, from the pre-quantisation value.
    """
    axes = POPULATION_AXES.get(class_name)
    if axes is None or len(axes) != len(bins):
        return ()
    from contracts.population import soft_bump_bins
    return tuple(soft_bump_bins(float(b), ax) for ax, b in zip(axes, bins))
```

### `contracts/registries.py:1142-1165` — def `population_for_slot_value`

```python
def population_for_slot_value(class_name: str,
                              slot_name: str,
                              value: Optional[float]
                              ) -> Tuple[float, ...]:
    """ONE slot's activity vector for one measured value, addressed BY NAME.

    The graded companion of `quantise(slot_spec(cls, name), value)`: the same
    unit-table entry, the same centre, so the vector and the bin name the
    same measurement.  Returns () when the slot or its axis is undeclared, or
    when the value is not finite.
    """
    spec = slot_spec(class_name, slot_name)
    axis = population_axis(class_name, slot_name)
    if spec is None or axis is None:
        return ()
    if value is None:
        # NO MEASUREMENT: the uninformative (uniform) activity, never a
        # fabricated value.
        return tuple([1.0 / axis.n_bins] * axis.n_bins)
    x = float(value)
    if not math.isfinite(x):
        return ()
    from contracts.population import soft_bump_bins
    return soft_bump_bins(population_centre(spec, x), axis)
```

### `contracts/registries.py:1168-1187` — def `population_from_named_vectors`

```python
def population_from_named_vectors(class_name: str,
                                  vectors: Dict[str, Sequence[float]]
                                  ) -> Tuple[Tuple[float, ...], ...]:
    """A whole population from per-slot vectors addressed BY NAME.

    The result is in the class' CURRENT slot order, so a reader can zip it
    with `slot_axes(class_name)` safely.  Returns () on any missing vector or
    a vector whose length is not its axis' bin count (never a mis-shaped
    population).
    """
    pairs = slot_axes(class_name)
    if not pairs:
        return ()
    out: List[Tuple[float, ...]] = []
    for spec, axis in pairs:
        vec = vectors.get(spec.name)
        if vec is None or len(vec) != axis.n_bins:
            return ()
        out.append(tuple(vec))
    return tuple(out)
```

### `contracts/registries.py:1221-1258` — def `population_from_values`

```python
def population_from_values(class_name: str,
                           values: Sequence[float]
                           ) -> Tuple[Tuple[float, ...], ...]:
    """The graded population of one node from its PRE-QUANTISATION values.

    Each axis' tuning bump is centred at the value's sub-bin position, so
    the activity vector carries the information the bin throws away -- the
    representation thesis: the full vector on the detection, the bin as a
    lookup key only.

    `values` are in the SAME ORDER and SPAN as the class' POPULATION_SLOTS
    layout. Returns () when the class has no declared layout or the arity
    disagrees (never a silent, mis-shaped population).

    [U22] The slot and its axis are paired BY NAME (`slot_axes`), not by
    position, so a reordered registry cannot move a measurement onto another
    quantity.
    """
    pairs = slot_axes(class_name)
    if not pairs or len(values) != len(pairs):
        return ()
    from contracts.population import soft_bump_bins
    out = []
    for v, (s, ax) in zip(values, pairs):
        if v is None:
            # NO MEASUREMENT for this slot: the axis carries the uniform
            # (uninformative) activity, which the overlap reads as 0.0 --
            # never a fabricated value.
            out.append(tuple([1.0 / ax.n_bins] * ax.n_bins))
            continue
        x = float(v)
        if not math.isfinite(x):
            return ()
        # The bump is centred on the UNIT TABLE's centre for this slot: the
        # same number the bins path quantises, so the graded reading and the
        # lookup index name the same measurement.
        out.append(soft_bump_bins(population_centre(s, x), ax))
    return tuple(out)
```

### `contracts/registries.py:1190-1218` — def `population_slot_vector`

```python
def population_slot_vector(population: Sequence[Sequence[float]],
                           class_name: str,
                           slot_name: str
                           ) -> Tuple[float, ...]:
    """ONE activity vector of a BUILT population, by the axis' NAME.

    Used when a population is projected ACROSS classes (the surface patch's
    material is the colour detection's own graded vector): addressing the
    source vector by name, never by its position in the source tuple.

    [U22b] A BUILT population is ordered by POPULATION_SLOTS, not by
    POPULATION_AXES: `population_from_values` / `population_for_slot_value` /
    `population_from_named_vectors` assemble in slot order.  Reading the
    position from the AXIS table (the pre-U22b form) was name-based only while
    the two tables happened to have the same order; a reversed axis table sent
    this reader to the wrong vector.

    `population_for_bins` is the exception: it returns one vector per AXIS in
    axis order (its caller supplies anonymous bins).  Do not pass its result
    here unless the two tables are known to share an order; use the bins
    directly instead.
    """
    names = [s.name for s in (POPULATION_SLOTS.get(class_name) or ())]
    if not population or slot_name not in names:
        return ()
    pos = names.index(slot_name)
    if pos >= len(population):
        return ()
    return tuple(population[pos])
```

### `contracts/registries.py:1261-1300` — def `population_values_in_span`

```python
def population_values_in_span(class_name: str,
                              values: Sequence[float]
                              ) -> Tuple[float, ...]:
    """The continuous values clamped into the class' declared spans.

    A value outside its slot's span is SATURATED the way the emitter's
    quantiser saturates it (the last bin of a linear slot) and WRAPS on a
    circular slot, so the graded bump lands on the same bin the coarse
    bin names: the two readings never disagree about the measurement.

    A None entry means "NO MEASUREMENT for this slot" and is carried
    through as such (the population then holds the uniform activity for
    that axis).

    Returns () when the class has no declared layout or the arity
    disagrees (never a silent, mis-shaped population).
    """
    slots = POPULATION_SLOTS.get(class_name)
    if not slots or len(slots) != len(values):
        return ()
    out: List[float] = []
    for v, s in zip(values, slots):
        if v is None:
            # no measurement for this slot: carried through as such.
            out.append(None)  # type: ignore[arg-type]
            continue
        x = float(v)
        if not math.isfinite(x):
            return ()
        span = s.hi - s.lo
        if span <= 0.0:
            out.append(float(s.lo))
            continue
        if s.circular:
            x = s.lo + ((x - s.lo) % span)
        else:
            # Saturate just below the top of the span: the last bin.
            x = min(max(x, s.lo), s.hi - 1e-9 * max(1.0, abs(span)))
        out.append(float(x))
    return tuple(out)
```

### `contracts/registries.py:666-673` — def `quantise`

```python
def quantise(spec: SlotSpec, value: float) -> int:
    """The BINS path for one slot: the bin index the emitter writes.

    Defined as the quantiser applied to the population centre of the
    measured value, so the lookup index and the graded bump can never name
    different bins of the same measurement.
    """
    return bin_at_centre(spec, bin_centre(spec, value))
```

### `contracts/registries.py:1115-1131` — def `slot_axes`

```python
def slot_axes(class_name: str) -> Tuple[Tuple[SlotSpec, PopAxis], ...]:
    """The class' (slot, axis) pairs, MATCHED BY SLOT NAME.

    Both tables are keyed by name, so the pairing is independent of the order
    either table was written in.  Returns () when a slot has no same-named
    axis (a layout disagreement is never mixed into a population).
    """
    slots = POPULATION_SLOTS.get(class_name) or ()
    axes = POPULATION_AXES.get(class_name) or ()
    by_name = {a.name: a for a in axes}
    pairs: List[Tuple[SlotSpec, PopAxis]] = []
    for s in slots:
        ax = by_name.get(s.name)
        if ax is None:
            return ()
        pairs.append((s, ax))
    return tuple(pairs)
```

### `contracts/registries.py:1308-1317` — def `slot_spec`

```python
def slot_spec(class_name: str, slot_name: str) -> Optional[SlotSpec]:
    """The unit-table entry of ONE slot of one class, by name.

    The lookup is by NAME, so it never depends on the order the table was
    written in.
    """
    for s in POPULATION_SLOTS.get(class_name, ()):
        if s.name == slot_name:
            return s
    return None
```

### `contracts/schema.py:119-119` — const `UNKNOWN`

```python
UNKNOWN: float = -999.0
```

### `contracts/slots.py:325-327` — def `orientation_theta`

```python
def orientation_theta(sig: Any, default: float = 0.0) -> float:
    """The THETA slot of whichever orientation class a signature is."""
    return slot_value(sig, orientation_class(sig), "theta", default=default)
```

### `contracts/slots.py:330-361` — def `orientation_theta_radians`

```python
def orientation_theta_radians(sig: Any, default: float = 0.0) -> float:
    """The AXIAL orientation in RADIANS, for every orientation family.

    The families do not share a convention, and reading one with another's
    constant silently halves or doubles the angle:

      * ORIENTATION / ORIENTATION_POL / ORIENTATION_SEGMENT: a BIN over
        [0, pi) whose declared cycle length is 24, read at the bin CENTRE
        ((q + 0.5) * pi / 24) -- the convention every geometry consumer in
        this tree already uses.
      * ORIENTATION_GABOR: a filter-BANK CHANNEL index, one channel of a
        pi-wide bank of GABOR_NT channels, at the channel CENTRE
        i * pi / GABOR_NT.  base.py records the historical bug of reading
        this index with ORIENTATION_N_THETA (=24) instead of the bank's 12:
        "measured in the read-back as a 90-degree pair scoring 45 degrees".

    This is the reader the ORIENTATION SPINE uses, so both of its sides (the
    binder that lays the continuity edges and the lens that chains them) read
    the same angle from the same signature.
    """
    cls = getattr(sig, "class_", "") or ""
    if cls in ("ORIENTATION_GABOR", "ORIENTATION_GABOR_CONTENT"):
        idx = slot_value(sig, cls, "theta_idx", default=default)
        return float(idx) * math.pi / GABOR_NT
    if cls in ("ORIENTATION_CONTENT",):
        q = slot_value(sig, "ORIENTATION_CONTENT", "theta", default=default)
        return (float(q) + 0.5) * math.pi / 24.0
    if cls in ORIENTATION_CLASSES:
        q = slot_value(sig, cls, "theta", default=default)
        n = CIRCULAR_CYCLE_LENGTHS.get(cls, {}).get(0, 24)
        return (float(q) + 0.5) * math.pi / float(n)
    return float(default)
```

### `contracts/slots.py:155-171` — def `slot_names`

```python
def slot_names(class_name: str) -> Tuple[str, ...]:
    """The slot names of a class, in slot order.  Empty when the class has
    no registered name table (the caller must then use positional access,
    which the static contract test flags)."""
    names = SLOT_NAMES.get(class_name)
    if names is not None:
        return names
    # The two RICH classes are shape-dependent (ORIENTATION_RICH_12_5),
    # but their layout is fixed by the layout function, so resolve the
    # base name and rebuild it for the class' own bank shape.
    base = _rich_base_name(class_name)
    if base is not None:
        nt, nsf = _rich_shape(class_name)
        layout = (b1_slot_layout(nt, nsf) if base == "ORIENTATION_RICH"
                  else b4_slot_layout(nt, nsf))
        return tuple(n for (n, *_rest) in layout)
    return ()
```

### `contracts/slots.py:236-243` — def `slot_slice`

```python
def slot_slice(sig: Any, class_name: str,
               names: Sequence[str]) -> Tuple[float, ...]:
    """The slots of a signature named `names`, IN THE SIGNATURE'S OWN SLOT
    ORDER (not the order asked for).  Used by the content projections,
    which slice a source class' tail or head."""
    want = {slot_index(class_name, n) for n in names}
    q = getattr(sig, "quantized", ())
    return tuple(float(q[i]) for i in sorted(want) if i < len(q))
```

### `contracts/slots.py:210-227` — def `slot_value`

```python
def slot_value(sig: Any, class_name: str, name: str,
               default: Optional[float] = None) -> float:
    """Read one slot of a signature BY NAME.

    `default` is returned when the signature is too short for the slot
    (a stale arity), which is the only tolerated failure: a short
    signature is a real possibility in a live graph and must not crash a
    reader.  A MISSING NAME is always an error.
    """
    idx = slot_index(class_name, name)
    q = getattr(sig, "quantized", ())
    if idx >= len(q):
        if default is None:
            raise IndexError(
                f"{class_name}.{name} is slot {idx} but the signature has "
                f"{len(q)} slots")
        return float(default)
    return float(q[idx])
```

### `contracts/spatial.py:19-51` — class `SpatialHash`

```python
class SpatialHash:
    """Uniform grid over 2D anchor positions.

    Deterministic iteration; cells keyed by (int, int). Neighbors
    queries return [(anchor_id, (x, y)), ...].
    """
    def __init__(self, positions, cell_size):
        self.cell_size = max(float(cell_size), 1e-9)
        self._cells = defaultdict(list)
        for anchor, pos in positions.items():
            if pos is None or len(pos) < 2:
                continue
            ci = int(pos[0] // self.cell_size)
            cj = int(pos[1] // self.cell_size)
            self._cells[(ci, cj)].append(
                (anchor, (float(pos[0]), float(pos[1]))))
        for key in self._cells:
            self._cells[key].sort(key=lambda ap: serialize_value(ap[0]))

    def neighbors(self, pos, radius):
        r_cells = int(math.ceil(radius / self.cell_size)) + 1
        ci = int(pos[0] // self.cell_size)
        cj = int(pos[1] // self.cell_size)
        r2 = radius * radius
        out = []
        for di in range(-r_cells, r_cells + 1):
            for dj in range(-r_cells, r_cells + 1):
                for anchor, p in self._cells.get((ci + di, cj + dj), ()):
                    dx = p[0] - pos[0]
                    dy = p[1] - pos[1]
                    if dx * dx + dy * dy <= r2:
                        out.append((anchor, p))
        return out
```

### `contracts/spatial.py:104-107` — def `_pos_dist`

```python
def _pos_dist(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    """Euclidean distance over at most 3 dims (workspace is 2D/3D)."""
    dims = min(len(a), len(b), 3)
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(dims)))
```

### `contracts/types.py:680-810` — class `Detection`

```python
class Detection:
    """Frozen value object for lens/binder-emitted detections.

    Deliberately NOT a @dataclass. The dataclass decorator's interaction
    with class-body __hash__ / __eq__ has produced a tp_hash desync on
    Python 3.11.9 where hash(d) dispatches to a slot wrapper instead of
    the class-dict __hash__, silently bypassing the cached serialized
    hash. An explicit class with __slots__ guarantees the declared
    methods are the ones actually invoked by hash() and ==.
    """

    __slots__ = (
        "k",
        "source_layer",
        "scale",
        "sigma",
        "alpha",
        "z",
        "t",
        "rho",
        "substrate_hash",
        "_hash_cache",
        "_curv_profile",
        # [STAGE 6 / R1] a ContourFragment's own midpoint and chord direction.
        # Carried like `_curv_profile`: not part of the signature, the
        # equality or the hash, so the node is the same node.  Read by
        # perception/attachment.py.
        "_frag_mid",
        "_frag_tangent",
        "_frag_host_arc",
        # [MISSION 6] A detection's OWN measured place position, in pixels.
        #
        # The node position used to be looked up in the step map by
        # `d.alpha`, and for the tiling lenses that key is the REGION index,
        # so every node took the region CENTROID.  A lens that measures a
        # better position (the Gabor pixel anchor, the keypoint layer) had
        # nowhere to put it.  Carried like `_frag_mid`: not part of the
        # signature, equality or hash, so the node is the same node and a
        # dark flag cannot move a single default bit.
        "_place_pos",
        # [L11] A keypoint detection's OWN anisotropy side-car:
        # (theta_normal, var_across, var_along, dim) in the keypoint's
        # frame.  Carried like `_place_pos`: not part of the signature,
        # the equality or the hash, so the node is the same node and a
        # dark flag cannot move a single default bit.  Read only by
        # opt-in anisotropic-kp consumers (deform / correspondence /
        # memory attention) as a measurement side-car.
        "_kp_aniso",
        # [M60-C / C3] The ORDER-ALONG-CHAIN successor of a Contour landmark.
        #
        # A contour chain is the grouping BACKBONE; the identity lives in the
        # curvature landmarks ON it, and their ORDER along the chain is the one
        # relation that says "this landmark precedes that one". Without it the
        # binder can only relate contour pairs by proximity -- which is what
        # CURVATURE_SIGN_CONTINUITY turned out to be doing (see C3), because the
        # chirality gate it rests on is constant on this corpus and the gate
        # therefore passes for every pair within 2R.
        #
        # Held WITHOUT duplicate mass: the value is the tuple
        #     (member_ordinal, arc_offset_wavelengths, turn_radians, closed)
        # for the successor member, and the successor is derived from `rho`'s
        # own ordinals, so it adds ORDER and no new node. Carried like
        # `_curv_profile`: not part of the signature, equality or hash, so the
        # contour node is the same node and a dark flag moves no default bit.
        "_chain_successor",
    )

    def __init__(
        self,
        k: str,
        source_layer: int,
        scale: int,
        sigma: TypedSignature,
        alpha: Any,
        z: float,
        t: int,
        rho: Tuple[Tuple, ...],
        substrate_hash: int = 0,
    ):
        object.__setattr__(self, "k", k)
        object.__setattr__(self, "source_layer", source_layer)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "sigma", sigma)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "rho", rho)
        object.__setattr__(self, "substrate_hash", substrate_hash)
        object.__setattr__(self, "_curv_profile", None)
        object.__setattr__(self, "_frag_mid", None)
        object.__setattr__(self, "_frag_tangent", None)
        object.__setattr__(self, "_frag_host_arc", None)
        object.__setattr__(self, "_place_pos", None)
        object.__setattr__(self, "_kp_aniso", None)
        object.__setattr__(self, "_chain_successor", None)
        object.__setattr__(
            self, "_hash_cache", hash_64_signed(serialize_detection(self))
        )

    def __setattr__(self, name, value):
        raise AttributeError(f"Detection is immutable; cannot set attribute {name!r}")

    def __delattr__(self, name):
        raise AttributeError(
            f"Detection is immutable; cannot delete attribute {name!r}"
        )

    def __hash__(self) -> int:
        return self._hash_cache

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Detection):
            return NotImplemented
        return (
            self.k == other.k
            and self.source_layer == other.source_layer
            and self.scale == other.scale
            and self.sigma == other.sigma
            and self.alpha == other.alpha
            and serialize_float(self.z) == serialize_float(other.z)
            and self.t == other.t
            and self.rho == other.rho
            and self.substrate_hash == other.substrate_hash
        )

    def __repr__(self) -> str:
        return (
            f"Detection(k={self.k!r}, source_layer={self.source_layer}, "
            f"scale={self.scale}, z={self.z}, t={self.t}, "
            f"substrate_hash={self.substrate_hash})"
        )
```

### `contracts/types.py:48-127` — class `EdgeType`

```python
class EdgeType(Enum):
    CO_ACTIVATION = 0
    TRANSITION = 1
    CO_MOTION = 2
    CONTRAST = 3
    PERIODICITY = 4
    PERSISTENCE = 5
    TOPOLOGY = 6
    DEGREE = 7
    CONTACT = 8
    SEQUENCE = 9
    SYNCHRONY = 13  # [P2-2] phase-locked onset synchrony (undirected)
    ORIENTATION_CONTINUITY = 14  # [v8] collinear oriented edges
    SURFACE_GROUPING = 15  # [v8] similar surface properties
    CURVATURE = 16  # [v9] adjacent-segment bend
    OCCLUSION = 17  # [v9] occlusion relation
    # v32 cross-lens binders
    CO_LOCATED = 18
    ORIENTATION_BEND = 19
    ORIENTATION_JUNCTION = 20
    # [PHASE B] Higher-tier structure (futurework3.md B.11). Emitted by
    # Binder.emit_pending_edges, partitioned by level: v2 = 21/22,
    # v4 = 23, lo_pit = 24/25, ait = 26.
    CONTOUR_CONTINUITY = 21
    JUNCTION_CONTOUR = 22
    CURVE_CONTAINMENT = 23
    PART_CONTAINMENT = 24
    REGION_CONTENT = 25
    # [PHASE B] B.11 values 27/28: the V2 lenses' link back to the
    # Orientation segments they summarize. Added in Step 3 (the final
    # spec's B.11 lists eight types, not six).
    CONTOUR_ORIENTATION = 27
    JUNCTION_ORIENTATION = 28
    # [V9 Track 2 - B.8] values 29-32. Additive registration: the
    # emitters land later in Track 2/3, so nothing reads these yet.
    PARALLEL = 31
    # [Pass 12] Relational edge types E8–E11
    SYMMETRY = 34
    BORDER_OWNERSHIP_EDGE = 37
    # [Pass 16] Relational edge types
    CURVATURE_SIGN_CONTINUITY = 38
    AMODAL_LINK = 39
    COCIRCULAR = 40
    SHARED_BOUNDARY = 41

    # [Pass 23] V4 non-Cartesian + chromatic/motion/3D relational edges
    CONCENTRICITY = 42
    TEXTURE_BOUNDARY_EDGE = 43
    SURFACE_FOLD = 44
    RADIALITY = 45
    SPIRALITY = 46
    COLOR_OPPONENT_BORDER = 47
    MOTION_OPPOSITION = 48
    CROSS_SCALE_IDENTITY = 49
    BINOCULAR_DISPARITY = 50
    LINE_TERMINATION = 51
    # [STAGE 6 / R1-R3] measured relations a correspondence can grow along
    BOUNDARY_ATTACHMENT = 52    # host boundary -> a local feature on it
    BOUNDARY_SUCCESSOR = 53     # consecutive member peaks of one chain
    ILLUSORY_INDUCER = 54       # illusory contour -> each of its inducers
    # [PLACEMENT] source -> target, carrying WHERE the target sits in the
    # SOURCE's OWN frame.  Directed (the frame belongs to the source), and
    # distinct from ORIENTATION_CONTINUITY so the shipped matcher's edge term
    # (which is frozen this mission) never consumes it.
    SOURCE_FRAME_PLACEMENT = 55

    # [MISSION 36 / PART C] THE DENSE LAYER, JOINED TO THE SPARSE PLACES.
    #
    # `DENSE_IN_PLACE` is place -> dense node: the place OWNS the dense content it
    # covers, and the payload is that dense node's position in the PLACE's own
    # axial frame.  This is the edge that gives a place a degree: before the join
    # every one of a cell's 518 places sat at degree 0 because the placement vector
    # was written into the matcher payload only, never into the graph.
    #
    # `DENSE_PROXIMITY` is dense -> dense, between two dense nodes that share a
    # place, carrying the TARGET's position in the SOURCE's own frame (the same
    # convention as SOURCE_FRAME_PLACEMENT: the frame belongs to the source).
    # Both are new values at the end of the enum so no shipped ordering changes.
    DENSE_IN_PLACE = 56
    DENSE_PROXIMITY = 57
```

### `contracts/types.py:335-397` — class `TypedSignature`

```python
class TypedSignature:
    kind: str
    type_tag: str = ""
    hash_value: int = 0
    class_: str = ""
    relation: str = ""
    quantized: Tuple[float, ...] = ()
    # [POPULATION CODING] Graded activity vectors, one per declared axis (see
    # core/registries.POPULATION_AXES). Deliberately EXCLUDED from the byte
    # serialization / hash / equality: the quantized bins are the coarse INDEX
    # (node identity, edge extraction), while the population is the graded
    # truth the similarity reads. Empty => bins-only (all legacy signatures).
    population: Tuple[Tuple[float, ...], ...] = ()

    def __post_init__(self):
        b = _typed_signature_bytes(self)
        object.__setattr__(self, "_bytes_cache", b)
        object.__setattr__(self, "_hash_cache", hash_64_signed(b))

    @staticmethod
    def opaque(type_tag: str, hash_value: int) -> "TypedSignature":
        return TypedSignature(kind="OPAQUE", type_tag=type_tag, hash_value=hash_value)

    def __hash__(self) -> int:
        return self._hash_cache

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TypedSignature):
            return False
        if self.kind != other.kind:
            return False
        if self.kind == "CANONICAL":
            return (
                self.class_ == other.class_
                and self.relation == other.relation
                and self.quantized == other.quantized
            )
        return self.type_tag == other.type_tag and self.hash_value == other.hash_value

    def serialize(self) -> bytes:
        return self._bytes_cache

    def compatible(self, other) -> bool:
        """Structural compatibility (§A.6): CANONICAL signatures match on
        class, relation, and quantized arity regardless of values."""
        if self.kind == "CANONICAL" and getattr(other, "kind", None) == "CANONICAL":
            return (
                self.class_ == other.class_
                and self.relation == other.relation
                and len(self.quantized) == len(other.quantized)
            )
        return False

    def similarity(self, other, context: Any = None) -> float:
        """Phase A dispatcher: Gaussian (default) or legacy linear L1.

        SIMILARITY_MODE is snapshotted at import (see _SIM_MODE). Both
        branches preserve the §2.21.5 contract (OPAQUE hash equality,
        CANONICAL class/relation/arity gate, unregistered class → 0.0).
        """
        base = _SIMILARITY_IMPL(self, other, context=context)
        from contracts.graded_features import feature_similarity
        return feature_similarity(self, other, base)
```

### `contracts/types.py:665-678` — def `serialize_detection`

```python
def serialize_detection(det: "Detection") -> bytes:
    return serialize_tuple(
        [
            serialize_bytes(det.k.encode()),
            serialize_int(det.source_layer),
            serialize_int(det.scale),
            serialize_bytes(_typed_signature_bytes(det.sigma)),
            _serialize_any(det.alpha),
            serialize_float(det.z),
            serialize_int(det.t),
            _serialize_any(det.rho),
            serialize_int(det.substrate_hash),
        ]
    )
```

### `enclosure/interior_field.py:472-541` — def `interior_field_for`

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
        from fixed_features.filters import luminance_adapt, opponent_channels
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

### `enclosure/interior_field.py:380-433` — def `interior_weighted_sample`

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

### caller `orchestrator/runner.py:18-46` (references `DenseField`)

```python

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
from attention_memory.attention_cfg import get_attn
from motion_ego_rigidity.ego_cohort import _ego_similarity_2d, _epoch_order, _founding_cohort
from attention_memory.freeze_witnesses import freeze_enc_contrast, freeze_fg_motion_frac
from attention_memory.provisional_seeds import provisional_seed_points
```

### caller `orchestrator/runner.py:183-211` (references `load_view`)

```python
                      descriptor_version: str = "v1",  # [Part 3] was "v2"
                      prev_geoms: Optional[Mapping[str, Any]] = None,
                      region: Optional[Sequence[float]] = None,
                      support_radius: Optional[float] = None,
                      live_ids: Any = None,
                      interior_map: Optional[np.ndarray] = None,
                      ego_sim: Any = None,
                      prev_pm: Any = None,
                      ) -> Tuple[Optional[PlaceMap], Optional[Dict[str, Any]], bool]:
    """Tracked L1 refresh. Returns (pm, geoms, geoms_reused).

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
    #: [Commit D/F17+F24] tracked-lane temporal inputs from the
    #: previous map: per-place frame prior (nearest-anchor blend in
    #: build_place_map) + border-gate hysteresis verdict.
    _frame_prior = None
    _prev_uniform = None
    if prev_pm is not None:
        try:
            _pplaces = list(getattr(prev_pm, "places", ()) or ())
```

### caller `orchestrator/runner.py:545-573` (references `coverage`)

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

### caller `scripts/inspect_channels.py:1-22` (references `load_view`)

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

### caller `scripts/inspect_channels.py:277-305` (references `load_view`)

```python
            cap["edges"], cap["kind_counts"] = geom_edges(
                r.current_geoms, cap.get("idx_of", {}))
        caps[t] = cap
        print(f"[{tag}] capture t={t} fresh={cap['tracked_fresh']} "
              f"belief={cap['belief']['active']}", flush=True)
    return caps, view0, r


def full_build(image, tag, t, tmpdir, z5=False):
    import fixed_features.frontend as frontend
    from channels_placemap.continuity import build_channel_geometries
    from channels_placemap.placemap import build_place_map
    pth = Path(tmpdir) / f"{tag}_full_{t}.png"
    Image.fromarray(image).save(pth)
    view = frontend.load_view(str(pth))
    pm = build_place_map(str(pth), view_id=f"{tag}:full{t}", object_id=tag,
                         descriptor_version="v1", view_input=view)  # [Part 3] was "v2"
    #: [Part 4] sole path (z5 flag kept only for CLI compatibility).
    geoms = build_channel_geometries(pm, str(pth), view_fields=view.fields)
    return view, pm, geoms


_Z5_FLAG = False  # set by main() (--enable-z5); legacy_tracked honours it


def _tracked_mode():
    #: [Build Z7a] actual active tracked-build mode name for titles
    #: (was a hardcoded "Z4 tracked map" even under --enable-z5).
    #: [Build Z7b] every title/label derives from this single source
```

### caller `scripts/make_xray_z8b.py:383-411` (references `linear_grey`)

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
    import channels_placemap.placemap as PM
    import fixed_features.frontend as FE
    from fixed_features.filters import linear_grey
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

### caller `scripts/pc_eval_build_f.py:200-228` (references `load_view`)

```python
                                    if code_digests is not None
                                    else _code_digests())))


def load_or_build_places(cache_dir: Path, path: Path, label: str,
                         variant: str, *, size: int,
                         colour_constancy: Optional[str] = None,
                         surface_lum_only: bool = True,
                         descriptor_version: str = "v1") -> PM.PlaceMap:
    key = _places_cache_key(label, variant, size, colour_constancy,
                            surface_lum_only, descriptor_version)
    fp = cache_dir / "maps" / (key + ".json")
    if fp.exists():
        return CT.PlaceMap.from_dict(json.loads(fp.read_text("utf-8")))
    view = frontend.load_view(str(path))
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
```

### caller `scripts/pc_eval_build_f.py:239-267` (references `load_view`)

```python
    #: survived continuity/perception edits).
    key = _sha1(dict(label=label, variant=variant, size=size,
                     edge_graph_mode="hybrid",
                     colour_constancy=colour_constancy,
                     surface_lum_only=bool(surface_lum_only),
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
```

### caller `scripts/pc_eval_build_h.py:220-248` (references `load_view`)

```python
    if load_size is not None:
        #: [Build P] resized pixels are different evidence: the key
        #: must distinguish them (omitted when None so historical
        #: cache keys -- and ETH-80 behaviour -- are untouched).
        _d["load_size"] = int(load_size)
    return _sha1(_d)


def load_or_build_places(cache_dir: Path, path: Path, label: str,
                         variant: str, *, size: int,
                         colour_constancy: Optional[str] = None,
                         surface_lum_only: bool = True,
                         descriptor_version: str = "v1",
                         load_size: Optional[int] = None) -> PM.PlaceMap:
    #: [Build P] `load_size` (opt-in): resize pixels at load_view
    #: time.  Default None = historical native-res path, so ETH-80
    #: eval callers stay bit-identical; the CO3D adapter passes
    #: load_size=size to bound native-res memory.
    key = _places_cache_key(label, variant, size, colour_constancy,
                            surface_lum_only, descriptor_version,
                            load_size=load_size)
    fp = cache_dir / "maps" / (key + ".json")
    if fp.exists():
        return CT.PlaceMap.from_dict(json.loads(fp.read_text("utf-8")))
    view = frontend.load_view(str(path), size=load_size)
    pm = PM.build_place_map(
        str(path), view_id="%s:%s" % (label, variant),
        object_id="obj/%s" % label, view_input=view,
        target=PLACE_MIN, colour_constancy=colour_constancy,
```

### caller `scripts/pc_eval_build_h.py:274-302` (references `load_view`)

```python
               colour_constancy=colour_constancy,
               surface_lum_only=bool(surface_lum_only),
               descriptor_version=descriptor_version,
               scales=scales, temps=temps,
               code_digests=_code_digests())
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
```

### caller `scripts/pc_eval_build_i.py:557-585` (references `load_view`)

```python
        with Image.open(src_path) as im:
            arr = np.asarray(im.convert("RGB"))
        B = arr.shape[0] // 4
        blocks = [arr[i * B:(i + 1) * B, j * B:(j + 1) * B].copy()
                  for i in range(4) for j in range(4)]
        perm16 = rng.permutation(16)
        arr2 = np.zeros_like(arr)
        for dst, src_i in enumerate(perm16):
            dy, dx = divmod(int(dst), 4)
            arr2[dy * B:(dy + 1) * B, dx * B:(dx + 1) * B] = blocks[src_i]
        perm_path = cache_dir / "images" / (
            "eth_%s_%s_patchperm_128x128.png" % (cat, folder.name))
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
```

### caller `scripts/pc_eval_video.py:381-409` (references `load_view`)

```python
    X = Vt[-1]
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
```

### caller `scripts/pc_eval_video.py:658-686` (references `load_view`)

```python
                              sigma_z=float(abs(b_t) * float(d.sigma_z)),
                              rigidity_err=float(d.rigidity_err or 0.0),
                              observable=True, reason="ok",
                              frame_view_id=pm_prev.view_id))
    diag["n_observable"] = len(out)
    return out, diag


def enroll(frames, tag, tmp_root):  # [Commit G2/F29] coverage_fill param removed (sole path)
    """Stored object from frame 0 (no depth lift: observable_z False)."""
    d = Path(tmp_root) / tag
    d.mkdir(parents=True, exist_ok=True)
    p0 = d / "frame0.png"
    Image.fromarray(frames[0]).save(p0)
    view = frontend.load_view(str(p0))
    pm0 = build_place_map(str(p0), view_id="stored:0", object_id=tag,
                          descriptor_version="v1", view_input=view)  # [Part 3] was "v2"
    geoms0 = build_channel_geometries(pm0, str(p0), view_fields=view.fields)
    stored = StoredObject(tag, (ViewGraph(pm0, geoms0),))
    return stored, view


def run_sequence(frames, tag, *, stage2=False, stage3=False, focal=None,
                 seed=0, bg_disp_px=1.0, verbose=True, geom=None,
                 extra_frames=None, extra_tag=None, lift_idx=(0, 1, 2, 3),
                 causal=False):
    from collections import Counter
    diag = {"verify": [], "channels": [], "deform": []}
    _vs, _cu, _dg = R.Stage1Runner._verify_staged, R._unified_channel_sum, DeformGraph.step
```

### caller `channels_placemap/continuity.py:339-367` (references `ViewFields`)

```python
                        int(math.ceil(JOINT_VALID_MIN_FRAC * d2.size)))
            if int(_joint.sum()) < _need:
                return 0.0
            d2 = d2[_joint]
    t = float(temp)
    if kernel_mode == "legacy":
        return float(math.exp(-float(np.mean(d2)) / t))
    return float(np.mean(np.exp(-d2 / t)))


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
```

### caller `channels_placemap/placemap.py:1-19` (references `load_view`)

```python
"""[M70 / Item 2] The master Place map: one shared map per view.

Salient landmarks (corners / junctions / blobs / peaks) plus non-redundant
sampling over the view's ACTIVE perception and dense-contrast structure --
``frontend.load_view`` graph anchors and ``dense_field`` nodes, never a
background-only scan and never an external mask.  Local patch support is
``SUPPORT_FRAC`` (12.5%, spec 10-15%) of the perception-derived active object
extent, pooled as polar rings x angular sectors in each Place's DIRECTED frame.

Frame provenance (Directed Frame Rule): ``frame_angle`` and ``theta`` are the
outward radial vector from the perception-derived centroid -- a directed axis
by construction, canonical [0, 2*pi).  Two frame modes are selectable:
``frame_mode="radial"`` (default, shipped behaviour) and
``frame_mode="polarity_gated"`` (opt-in ablation: gradient polarity wins at
EVERY radius when the local structure coherence clears the floor).

Fovea hook (M70 v2 / section 7): ``region=(cx, cy, extent)`` restricts the
active anchor population (and therefore ``object_frame``) to a disk of
radius ``extent / 2`` around ``(cx, cy)``. ``region=None`` uses the full view.
```

### caller `channels_placemap/placemap.py:71-99` (references `ViewInput`)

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
```

### caller `channels_placemap/placemap.py:147-175` (references `load_view`)

```python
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
```

### caller `channels_placemap/placemap_frame.py:5-33` (references `_rgb01`)

```python
(The b2_proposers frame-exclusion lives in build_place_map, which
stays in the placemap.py facade.)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import fixed_features.frontend as frontend
import contracts.contracts as CT
from contracts.contracts import COLOUR_CONSTANCY_MODES, READOUT_DIMS, READOUT_SCALES, Place, PlaceMap, PlaceReadouts
from channels_placemap.placemap_v2_precompute import TWO_PI, PLACE_TARGET, PLACE_MIN, PLACE_MAX, SUPPORT_FRAC, N_RINGS, N_SECTORS, COVERAGE_GATE, COUNT_VARIATION_MAX, OBJECT_CORE_FRAC, MIN_SEP_LADDER, MIN_SEP_RELAXED_FRAC, SECTOR_CENTERS, RING_RADII, BOUNDARY_DIM, COLOUR_DIM, SURFACE_DIM, STRUCTURE_DIM, SMOOTH_SIGMA_FRAC, POLARITY_COHERENCE_MIN, RADIAL_BLEND_LO, RADIAL_BLEND_HI, CURVATURE_COHERENCE_MIN, CURVATURE_GRAD_MIN, RGH_FLOOR, ISOTROPY_SHRINK, ORIENT_BINS, _FAMILY_BY_CLASS, _FAMILY_PRIORITY
from channels_placemap.placemap_v2_precompute import FIGURE_BORDER_DELTA_E, FIGURE_BORDER_FRAC, FIGURE_BORDER_INLIER_FRAC, FIGURE_PIXEL_EPS, FIGURE_PIXEL_MIN_COUNT, FIGURE_RAMP_LO, FIGURE_RAMP_MIN_HI, GRID_SCALE_INDEX, GRID_SITE_FACTOR, _rgb_to_lab, _rgb01, _illuminant_valid_mask, _uniform_border_stats, _border_inlier_frac, _border_mask
from channels_placemap.placemap_readouts import _sample
#: [Commit G2/F31] public in_region lives in geometry.py (alias kept)
from channels_placemap.geometry import in_region as _in_region


def figure_weight_map(img: np.ndarray, prev_uniform: bool = None
                      ) -> Tuple[np.ndarray, bool]:
    """Return ``(weight_map, uniform_border)`` for one RGB view.

    The backdrop colour is the per-channel Lab median of the frame border.
    The border must be UNIFORM (>= 90% of its pixels within 16 delta-E of that
    median) before any background colour is trusted.  On a uniform border the
    map is a soft ramp in [0, 1] on Lab distance from the backdrop: 0 = the
    backdrop itself, 1 = clearly different (figure/interior).  On a cluttered
```

### caller `channels_placemap/placemap_frame.py:43-71` (references `srgb_to_linear`)

```python
    [Commit D/F24] ``prev_uniform`` (tracked lane only): HYSTERESIS --
    when the border inlier fraction is within +/-0.05 of the 0.90
    threshold, the previous verdict is kept instead of flip-flopping
    frame to frame (which toggled colour_constancy + figure weighting
    on borderline views).  ``None`` (fresh builds) = no hysteresis.
    """
    rgb = np.asarray(img)
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    if h < 4 or w < 4:
        return np.ones((h, w), dtype=np.float64), False
    L, A, B = _rgb_to_lab(rgb)
    #: [Remediation R3/F6] SAME measurable-pixel restriction as
    #: colour_fields' gate fallback: clipped/shadow border pixels
    #: cannot swing the uniform verdict (one gate per view, F6).
    from fixed_features.filters import srgb_to_linear as _s2l
    _valid = _illuminant_valid_mask(_s2l(_rgb01(rgb)))
    _inl, mL, mA, mB = _border_inlier_frac(L, A, B, _border_mask(h, w),
                                           valid=_valid)
    uniform = bool(_inl >= FIGURE_BORDER_INLIER_FRAC)
    if prev_uniform is not None and abs(_inl - FIGURE_BORDER_INLIER_FRAC) < 0.05:
        uniform = bool(prev_uniform)
    if not uniform:
        return np.ones((h, w), dtype=np.float64), False
    d = np.sqrt((L - mL) ** 2 + (A - mA) ** 2 + (B - mB) ** 2)
    p995 = float(np.percentile(d, 99.5)) if d.size else 0.0
    hi = max(FIGURE_RAMP_MIN_HI, 0.6 * p995)
    ramp = np.clip((d - FIGURE_RAMP_LO) / max(hi - FIGURE_RAMP_LO, 1e-6),
                   0.0, 1.0)
    return ramp, True
```
