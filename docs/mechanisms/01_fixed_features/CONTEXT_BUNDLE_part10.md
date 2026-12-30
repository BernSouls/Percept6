### `core/registries.py:46-292` — const `CONSTITUTIONAL_RANGES`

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

### `core/registries.py:1508-1508` — const `GABOR_NSF`

```python
GABOR_NSF: int = _GABOR_NSF
```

### `core/registries.py:1506-1506` — const `GABOR_NT`

```python
GABOR_NT: int = _GABOR_NT
```

### `core/registries.py:442-486` — const `POPULATION_AXES`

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

### `core/registries.py:677-954` — const `POPULATION_SLOTS`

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
    # ENDSTOPPED (lenses/derived_base.py): the terminator orientation (24,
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
    # BORDER_OWNERSHIP (lenses/v2.py, the fragment path): the arc position,
    # the SIGNED ownership direction, the signed curvature and the strength.
    "BORDER_OWNERSHIP": (
        _slot("arc", "arc_fraction", 0.0, 1.0, 8),
        _slot("signed_dir", "signed_direction", -1.0, 1.0, 8),
        _slot("curvature", "signed_curvature", -1.0, 1.0, 8),
        _slot("strength", "confidence", 0.0, 1.0, 8),
    ),
    # TEXTURE_BOUNDARY (lenses/v2.py, the FIELD arm -- the live one): the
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
    # COLOR_BOUNDARY (lenses/v2.py): the OPPONENT-COLOUR sibling of TEXTURE_BOUNDARY, with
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
    # SURFACE_PATCH (lenses/v4.py): the shape (the curvature-variance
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
    # JUNCTION (lenses/v2.py): the degree (the arm count), the reference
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
    # CONTOUR (lenses/v2.py, derived_common._contour_slots): the arc length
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
    # REGION_SHAPE (lenses/v4.py, B14 + B22): the 16 curvature-histogram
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
    # CURVE_COMPLEX (lenses/v4.py, B.8): the contour count, the junction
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
    # ILLUSORY_CONTOUR (lenses/v4.py, B17): the completed orientation (the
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

### `core/registries.py:1859-1859` — const `SLOT_WEIGHT_PRIORS`

```python
SLOT_WEIGHT_PRIORS: Dict[str, Tuple[float, ...]] = {}
```

### `core/registries.py:359-407` — def `_verify_circular_ranges`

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

### `core/registries.py:1341-1343` — def `b1_class_name`

```python
def b1_class_name(nt: int, nsf: int) -> str:
    """Canonical identifier for B1 hypercolumn population schema."""
    return f"ORIENTATION_RICH_{nt}_{nsf}"
```

### `core/registries.py:1414-1464` — def `b1_slot_layout`

```python
def b1_slot_layout(nt: int, nsf: int) -> Tuple[Tuple[str, float, float, Optional[float], str], ...]:
    """The unit table of ORIENTATION_RICH_{nt}_{nsf}:
    (name, lo, hi, period, weight_block).

    The order IS the slot order.  The weight BLOCK names the group a slot
    belongs to; perception/rich.py turns a block into a weight (the weights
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

### `core/registries.py:1345-1347` — def `b4_class_name`

```python
def b4_class_name(nt: int, nsf: int) -> str:
    """Canonical identifier for B4 second-order texture schema."""
    return f"TEXTURE_RICH_{nt}_{nsf}"
```

### `core/registries.py:1311-1313` — def `get_population_axes`

```python
def get_population_axes(class_name: str) -> Optional[Tuple[PopAxis, ...]]:
    """The declared population layout for a class, or None (bins only)."""
    return POPULATION_AXES.get(class_name)
```

### `core/registries.py:38-43` — def `is_absent`

```python
def is_absent(value: Any) -> bool:
    """True when a slot carries the ABSENT marker (no measurement)."""
    try:
        return float(value) == ABSENT
    except (TypeError, ValueError):
        return False
```

### `core/registries.py:1125-1130` — def `population_axis`

```python
def population_axis(class_name: str, axis_name: str) -> Optional[PopAxis]:
    """ONE axis of a class, by NAME (None when the class declares none)."""
    for ax in POPULATION_AXES.get(class_name) or ():
        if ax.name == axis_name:
            return ax
    return None
```

### `core/registries.py:1069-1085` — def `population_for_bins`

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
    from core.population import soft_bump_bins
    return tuple(soft_bump_bins(float(b), ax) for ax, b in zip(axes, bins))
```

### `core/registries.py:1133-1156` — def `population_for_slot_value`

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
    from core.population import soft_bump_bins
    return soft_bump_bins(population_centre(spec, x), axis)
```

### `core/registries.py:1159-1178` — def `population_from_named_vectors`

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

### `core/registries.py:1212-1249` — def `population_from_values`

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
    from core.population import soft_bump_bins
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

### `core/registries.py:1181-1209` — def `population_slot_vector`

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

### `core/registries.py:1252-1291` — def `population_values_in_span`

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

### `core/registries.py:662-669` — def `quantise`

```python
def quantise(spec: SlotSpec, value: float) -> int:
    """The BINS path for one slot: the bin index the emitter writes.

    Defined as the quantiser applied to the population centre of the
    measured value, so the lookup index and the graded bump can never name
    different bins of the same measurement.
    """
    return bin_at_centre(spec, bin_centre(spec, value))
```

### `core/registries.py:1106-1122` — def `slot_axes`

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

### `core/registries.py:1299-1308` — def `slot_spec`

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

### `core/schema.py:127-127` — const `UNKNOWN`

```python
UNKNOWN: float = -999.0
```

### `core/slots.py:333-335` — def `orientation_theta`

```python
def orientation_theta(sig: Any, default: float = 0.0) -> float:
    """The THETA slot of whichever orientation class a signature is."""
    return slot_value(sig, orientation_class(sig), "theta", default=default)
```

### `core/slots.py:338-369` — def `orientation_theta_radians`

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

### `core/slots.py:163-179` — def `slot_names`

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

### `core/slots.py:244-251` — def `slot_slice`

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

### `core/slots.py:218-235` — def `slot_value`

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

### `core/spatial.py:19-51` — class `SpatialHash`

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

### `core/spatial.py:104-107` — def `_pos_dist`

```python
def _pos_dist(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    """Euclidean distance over at most 3 dims (workspace is 2D/3D)."""
    dims = min(len(a), len(b), 3)
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(dims)))
```

### `core/types.py:698-828` — class `Detection`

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

### `core/types.py:66-145` — class `EdgeType`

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

### `core/types.py:353-415` — class `TypedSignature`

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
        from core.graded_features import feature_similarity
        return feature_similarity(self, other, base)
```

### `core/types.py:683-696` — def `serialize_detection`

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

### `parameters/_text.py:557-557` — const `B18_NOISE_FLOOR`

```python
B18_NOISE_FLOOR: float = 0.01
```

### `parameters/_text.py:559-559` — const `B18_SIGMA0`

```python
B18_SIGMA0: float = 0.02         # semisaturation floor
```

### `parameters/_text.py:567-567` — const `B18_SURROUND_RATIO`

```python
B18_SURROUND_RATIO: float = 3.0
```

### `parameters/_text.py:561-561` — const `B18_W_CENTER`

```python
B18_W_CENTER: float = 1.0        # weight of the (theta, sf) cross-channel pool
```

### `parameters/_text.py:563-563` — const `B18_W_SURROUND`

```python
B18_W_SURROUND: float = 1.0      # weight of the spatial surround
```

### `parameters/_text.py:345-345` — const `B1_HIST_CLAMP`

```python
B1_HIST_CLAMP = 0.2
```

### `parameters/_text.py:363-363` — const `B1_NORM_SIGMA`

```python
B1_NORM_SIGMA: float = 0.05
```

### `parameters/_text.py:365-365` — const `B1_NORM_SIGMA_THETA`

```python
B1_NORM_SIGMA_THETA: float = 1.2
```

### `parameters/_text.py:359-359` — const `B1_PHASE_ACROSS_SIGMA`

```python
B1_PHASE_ACROSS_SIGMA: float = 2.0
```

### `parameters/_text.py:349-349` — const `B1_PHASE_R_MIN`

```python
B1_PHASE_R_MIN = 0.1
```

### `parameters/_text.py:551-551` — const `B2_COS_SIGMA_SF`

```python
B2_COS_SIGMA_SF: float = 0.8
```

### `parameters/_text.py:279-279` — const `BETA_F_CHANNEL`

```python
BETA_F_CHANNEL = 0.95
```

### `parameters/_text.py:370-370` — const `BINDER_COMPLETE_POSITION_MAP`

```python
BINDER_COMPLETE_POSITION_MAP = True
```

### `parameters/_text.py:193-193` — const `BO_COLOR_WEIGHT`

```python
BO_COLOR_WEIGHT: float = 0.2
```

### `parameters/_text.py:197-197` — const `BO_CUE_SCALE`

```python
BO_CUE_SCALE: float = 2.0
```

### `parameters/_text.py:189-189` — const `BO_CURVATURE_WEIGHT`

```python
BO_CURVATURE_WEIGHT: float = 0.4
```

### `parameters/_text.py:201-201` — const `BO_FRAGMENT_OWNERSHIP_ENABLED`

```python
BO_FRAGMENT_OWNERSHIP_ENABLED: bool = True
```

### `parameters/_text.py:199-199` — const `BO_GRAVITY_SCALE`

```python
BO_GRAVITY_SCALE: float = 10.0
```

### `parameters/_text.py:195-195` — const `BO_GRAVITY_WEIGHT`

```python
BO_GRAVITY_WEIGHT: float = 0.1
```

### `parameters/_text.py:187-187` — const `BO_RICHNESS_FALLBACK`

```python
BO_RICHNESS_FALLBACK: float = 0.0
```

### `parameters/_text.py:185-185` — const `BO_TEXTURE_BIN_MAX`

```python
BO_TEXTURE_BIN_MAX: float = 9.0
```

### `parameters/_text.py:191-191` — const `BO_TEXTURE_WEIGHT`

```python
BO_TEXTURE_WEIGHT: float = 0.3
```

### `parameters/_text.py:706-706` — const `CHAIN_ANCHOR_OFFSET`

```python
CHAIN_ANCHOR_OFFSET: int = 100_000
```

### `parameters/_text.py:429-429` — const `CHROMATIC_ORIENTED_BANK`

```python
CHROMATIC_ORIENTED_BANK = True
```

### `parameters/_text.py:620-620` — const `COLOR_ACHROMATIC_EPS`

```python
COLOR_ACHROMATIC_EPS: float = 0.02
```

### `parameters/_text.py:600-600` — const `COLOR_BY_BINS`

```python
COLOR_BY_BINS: int = 12
```

### `parameters/_text.py:614-614` — const `COLOR_BY_WEIGHT`

```python
COLOR_BY_WEIGHT: float = 1.8
```

### `parameters/_text.py:414-414` — const `COLOR_CONTRAST_RADIUS`

```python
COLOR_CONTRAST_RADIUS = 3
```

### `parameters/_text.py:604-604` — const `COLOR_HUE_BINS`

```python
COLOR_HUE_BINS: int = 16  # Circular -> range 8.0
```

### `parameters/_text.py:618-618` — const `COLOR_ILLUM_FRAC`

```python
COLOR_ILLUM_FRAC: float = 0.25
```

### `parameters/_text.py:610-610` — const `COLOR_LOG_OPPONENT_ALPHA_LM`

```python
COLOR_LOG_OPPONENT_ALPHA_LM: float = 1.5
```

### `parameters/_text.py:612-612` — const `COLOR_LOG_OPPONENT_ALPHA_S`

```python
COLOR_LOG_OPPONENT_ALPHA_S: float = 2.5 * 1.8  # = 4.5
```

### `parameters/_text.py:596-596` — const `COLOR_LUM_BINS`

```python
COLOR_LUM_BINS: int = 8
```

### `parameters/_text.py:608-608` — const `COLOR_RETINEX_SIGMA_COARSE_RATIO`

```python
COLOR_RETINEX_SIGMA_COARSE_RATIO: float = 4.0 # S channels (coarse detail)
```

### `parameters/_text.py:606-606` — const `COLOR_RETINEX_SIGMA_FINE_RATIO`

```python
COLOR_RETINEX_SIGMA_FINE_RATIO: float = 1.0   # L/M channels (fine detail)
```

### `parameters/_text.py:598-598` — const `COLOR_RG_BINS`

```python
COLOR_RG_BINS: int = 16
```

### `parameters/_text.py:602-602` — const `COLOR_SAT_BINS`

```python
COLOR_SAT_BINS: int = 8
```

### `parameters/_text.py:616-616` — const `COLOR_SAT_SCALE`

```python
COLOR_SAT_SCALE: float = 3.0
```

### `parameters/_text.py:471-471` — const `CONTENT_CELL_ENERGY_FLOOR`

```python
CONTENT_CELL_ENERGY_FLOOR: float = 0.01
```

### `parameters/_text.py:465-465` — const `CONTENT_CELL_ENERGY_FRAC`

```python
CONTENT_CELL_ENERGY_FRAC: float = 0.30
```

### `parameters/_text.py:476-476` — const `CONTENT_KEYPOINT_SEP_PX`

```python
CONTENT_KEYPOINT_SEP_PX: float = 8.0
```

### `parameters/_text.py:478-478` — const `CONTENT_NODE_MAX_PER_KIND`

```python
CONTENT_NODE_MAX_PER_KIND: int = 120
```

### `parameters/_text.py:461-461` — const `CONTENT_WINDOW_ENERGY_FRAC`

```python
CONTENT_WINDOW_ENERGY_FRAC: float = 0.5
```

### `parameters/_text.py:463-463` — const `CONTENT_WINDOW_MAX_PX`

```python
CONTENT_WINDOW_MAX_PX: float = 48.0
```

### `parameters/_text.py:179-179` — const `CONTOUR_CORNER_TURN_FRAC`

```python
CONTOUR_CORNER_TURN_FRAC: float = 0.25      # corner if |turn| > 0.25 * pi
```

### `parameters/_text.py:79-79` — const `CONTOUR_FRAGMENT_KAPPA_CAP`

```python
CONTOUR_FRAGMENT_KAPPA_CAP = 8.0
```

### `parameters/_text.py:77-77` — const `CONTOUR_FRAGMENT_LEN_FRAC`

```python
CONTOUR_FRAGMENT_LEN_FRAC = 0.35
```

### `parameters/_text.py:183-183` — const `CONTOUR_GEOM_BAND_BINS`

```python
CONTOUR_GEOM_BAND_BINS: int = 3             # corners within this many bins of 90 deg use geometry
```

### `parameters/_text.py:175-175` — const `CONTOUR_N_SEQ`

```python
CONTOUR_N_SEQ: int = 20
```

### `parameters/_text.py:177-177` — const `CONTOUR_SEQ_LEVELS`

```python
CONTOUR_SEQ_LEVELS: int = 9                 # odd: zero sits on the centre level
```

### `parameters/_text.py:156-156` — const `CONTOUR_SPINE_MAP`

```python
CONTOUR_SPINE_MAP: bool = os.environ.get("CONTOUR_SPINE_MAP", "1") != "0"
```

### `parameters/_text.py:181-181` — const `CONTOUR_TOTAL_TURN_MAX`

```python
CONTOUR_TOTAL_TURN_MAX: float = 8.0 * math.pi
```

### `parameters/_text.py:710-710` — const `CORNER_ANCHOR_OFFSET`

```python
CORNER_ANCHOR_OFFSET: int = 200_000
```

### `parameters/_text.py:716-716` — const `CORNER_MIN_TURN`

```python
CORNER_MIN_TURN: float = 0.60
```

### `parameters/_text.py:624-624` — const `CURVE_COMPLEX_TEMPLATE_BINS`

```python
CURVE_COMPLEX_TEMPLATE_BINS: int = 8
```

### `parameters/_text.py:269-269` — const `DELTA_CHANNEL_HYST`

```python
DELTA_CHANNEL_HYST = 0.02
```

### `parameters/_text.py:304-304` — const `DENSE_NORMALISER`

```python
DENSE_NORMALISER: str = "local"
```

### `parameters/_text.py:412-412` — const `DIVISIVE_ANISO_POOL_RADIUS`

```python
DIVISIVE_ANISO_POOL_RADIUS = 16.0   # px; NOT DIVISIVE_POOL_RADIUS
```

### `parameters/_text.py:396-396` — const `DIVISIVE_POOL_SIGMA`

```python
DIVISIVE_POOL_SIGMA = 2.0
```

### `parameters/_text.py:392-392` — const `DIVISIVE_SIGMA`

```python
DIVISIVE_SIGMA = 0.1
```

### `parameters/_text.py:410-410` — const `DIVISIVE_SIGMA_SF`

```python
DIVISIVE_SIGMA_SF = 0.8             # log2 spatial-frequency width
```

### `parameters/_text.py:406-406` — const `DIVISIVE_SIGMA_THETA`

```python
DIVISIVE_SIGMA_THETA = 1.2          # orientation pooling width, radians
```

### `parameters/_text.py:400-400` — const `DIVISIVE_W_CROSS`

```python
DIVISIVE_W_CROSS = 0.3
```

### `parameters/_text.py:398-398` — const `DIVISIVE_W_SPATIAL`

```python
DIVISIVE_W_SPATIAL = 0.7
```

### `parameters/_text.py:573-573` — const `ENDSTOP_DOUBLE_RATIO`

```python
ENDSTOP_DOUBLE_RATIO: float = 0.6
```

### `parameters/_text.py:571-571` — const `ENDSTOP_ENERGY_FRAC`

```python
ENDSTOP_ENERGY_FRAC: float = 0.25
```

### `parameters/_text.py:575-575` — const `ENDSTOP_EPS`

```python
ENDSTOP_EPS: float = 1e-6
```

### `parameters/_text.py:569-569` — const `ENDSTOP_FLANK_KAPPA`

```python
ENDSTOP_FLANK_KAPPA: float = 1.5
```

### `parameters/_text.py:577-577` — const `ENDSTOP_NMS_MULT`

```python
ENDSTOP_NMS_MULT: float = 2.0
```

### `parameters/_text.py:579-579` — const `ENDSTOP_RIM_FRAC`

```python
ENDSTOP_RIM_FRAC: float = 1.0
```

### `parameters/_text.py:9-9` — const `EPSILON`

```python
EPSILON = 1e-9
```

### `parameters/_text.py:275-275` — const `ETA_CTX_CHANNEL`

```python
ETA_CTX_CHANNEL = 0.05
```

### `parameters/_text.py:277-277` — const `ETA_FAT_CHANNEL`

```python
ETA_FAT_CHANNEL = 0.05
```

### `parameters/_text.py:136-136` — const `FE_KEYPOINTS`

```python
FE_KEYPOINTS: bool = os.environ.get("FE_KEYPOINTS", "0") != "0"
```

### `parameters/_text.py:138-138` — const `FE_PLACE_LAYER`

```python
FE_PLACE_LAYER: bool = os.environ.get("FE_PLACE_LAYER", "0") != "0"
```

### `parameters/_text.py:733-733` — const `FE_SOFT_CHANNEL_GATE`

```python
FE_SOFT_CHANNEL_GATE: bool = True
```

### `parameters/_text.py:743-743` — const `FE_SOFT_GATE_BAND`

```python
FE_SOFT_GATE_BAND: float = 0.10
```

### `parameters/_text.py:754-754` — const `FE_SOFT_GATE_CENTRE_SHIFT`

```python
FE_SOFT_GATE_CENTRE_SHIFT: float = 0.0
```

### `parameters/_text.py:747-747` — const `FE_SOFT_GATE_NOISE_FLOOR`

```python
FE_SOFT_GATE_NOISE_FLOOR: float = 0.05
```

### `parameters/_text.py:738-738` — const `FE_SOFT_GATE_PERCENTILE`

```python
FE_SOFT_GATE_PERCENTILE: float = 0.95
```

### `parameters/_text.py:133-134` — const `FE_SUBPIXEL_GABOR_ANCHOR`

```python
FE_SUBPIXEL_GABOR_ANCHOR: bool = os.environ.get(
    "FE_SUBPIXEL_GABOR_ANCHOR", "0") != "0"
```

### `parameters/_text.py:723-723` — const `FE_SUBPIXEL_PEAK_POS`

```python
FE_SUBPIXEL_PEAK_POS: bool = False
```

### `parameters/_text.py:367-367` — const `FFT_KERNEL_THRESHOLD`

```python
FFT_KERNEL_THRESHOLD = 31
```

### `parameters/_text.py:331-331` — const `GABOR_ASPECT`

```python
GABOR_ASPECT = 0.5
```

### `parameters/_text.py:351-351` — const `GABOR_COMPLEX_POOL_RF_FRAC`

```python
GABOR_COMPLEX_POOL_RF_FRAC: float = 0.3
```

### `parameters/_text.py:355-355` — const `GABOR_COMPLEX_POOL_SIGMA_THETA`

```python
GABOR_COMPLEX_POOL_SIGMA_THETA: float = 0.0
```

### `parameters/_text.py:333-333` — const `GABOR_KERNEL_MAX`

```python
GABOR_KERNEL_MAX = 113
```

### `parameters/_text.py:335-337` — const `GABOR_KERNEL_SIZE_FROM_MAX_SIGMA`

```python
GABOR_KERNEL_SIZE_FROM_MAX_SIGMA: bool = (
    os.environ.get("GABOR_KERNEL_SIZE_FROM_MAX_SIGMA", "1") == "1"
)
```

### `parameters/_text.py:319-319` — const `GABOR_N_SF`

```python
GABOR_N_SF = 5
```

### `parameters/_text.py:317-317` — const `GABOR_N_THETA`

```python
GABOR_N_THETA = 12
```

### `parameters/_text.py:327-327` — const `GABOR_SF_MAX`

```python
GABOR_SF_MAX = 0.35
```

### `parameters/_text.py:325-325` — const `GABOR_SF_MIN`

```python
GABOR_SF_MIN = 0.06
```

### `parameters/_text.py:329-329` — const `GABOR_SIGMA_X_FRAC`

```python
GABOR_SIGMA_X_FRAC = 0.56
```

### `parameters/_text.py:765-765` — const `GREY_FORM`

```python
GREY_FORM: str = os.environ.get("GREY_FORM", "linear")
```

### `parameters/_text.py:117-117` — const `HIGHER_LENS_ENABLED`

```python
HIGHER_LENS_ENABLED: bool = True
```

### `parameters/_text.py:416-416` — const `ILLUMINANT_TOP_FRAC`

```python
ILLUMINANT_TOP_FRAC = 0.1
```

### `parameters/_text.py:648-648` — const `ILLUSORY_ANGLE_TOL_RAD`

```python
ILLUSORY_ANGLE_TOL_RAD: float = math.pi / 12.0
```

### `parameters/_text.py:650-650` — const `ILLUSORY_MAX_CANDIDATES`

```python
ILLUSORY_MAX_CANDIDATES: int = 1000
```

### `parameters/_text.py:503-503` — const `INTERIOR_PROBE_PX`

```python
INTERIOR_PROBE_PX: float = 3.0
```

### `parameters/_text.py:519-519` — const `JUNCTION_ARM_CLUSTER_TOL`

```python
JUNCTION_ARM_CLUSTER_TOL: float = math.pi / 36.0
```

### `parameters/_text.py:588-588` — const `JUNCTION_COLLINEAR_TOL`

```python
JUNCTION_COLLINEAR_TOL: float = math.pi / 6.0  # radians (30 deg) for T/X collinearity
```

### `parameters/_text.py:122-123` — const `JUNCTION_FAMILY_SPLIT`

```python
JUNCTION_FAMILY_SPLIT: bool = os.environ.get(
    "JUNCTION_FAMILY_SPLIT", "1") != "0"
```

### `parameters/_text.py:592-592` — const `JUNCTION_SATURATION_ARMS`

```python
JUNCTION_SATURATION_ARMS: int = 4              # Arm count where z saturates to 1.0
```

### `parameters/_text.py:590-590` — const `JUNCTION_STAR_TOL`

```python
JUNCTION_STAR_TOL: float = math.pi / 12.0      # radians (15 deg) base tolerance for Star uniformity
```

### `parameters/_text.py:271-271` — const `KAPPA_CHANNEL_THETA`

```python
KAPPA_CHANNEL_THETA = 0.05
```

### `parameters/_text.py:160-160` — const `KAPPA_CONTOUR_CONTINUITY`

```python
KAPPA_CONTOUR_CONTINUITY = 2.0
```

### `parameters/_text.py:281-281` — const `KAPPA_C_CHANNEL`

```python
KAPPA_C_CHANNEL = 0.05
```

### `parameters/_text.py:646-646` — const `KAPPA_ILLUSORY_MAX_GAP`

```python
KAPPA_ILLUSORY_MAX_GAP: float = 6.0
```

### `parameters/_text.py:594-594` — const `KAPPA_JUNCTION_RADIUS`

```python
KAPPA_JUNCTION_RADIUS: float = 2.0
```

### `parameters/_text.py:283-283` — const `KAPPA_R_CHANNEL`

```python
KAPPA_R_CHANNEL = 0.05
```

### `parameters/_text.py:158-158` — const `KAPPA_SURROUND_SUPPRESS`

```python
KAPPA_SURROUND_SUPPRESS = 1.5
```

### `parameters/_text.py:790-790` — const `KP_ANISOTROPY_RATIO`

```python
KP_ANISOTROPY_RATIO: bool = os.environ.get("KP_ANISOTROPY_RATIO", "1") != "0"
```

### `parameters/_text.py:779-780` — const `KP_GRADED_POPULATION`

```python
KP_GRADED_POPULATION: bool = os.environ.get(
    "KP_GRADED_POPULATION", "0") != "0"
```

### `parameters/_text.py:767-768` — const `KP_GRADED_SIMILARITY`

```python
KP_GRADED_SIMILARITY: bool = os.environ.get(
    "KP_GRADED_SIMILARITY", "0") != "0"
```

### `parameters/_text.py:770-770` — const `KP_GRADED_VARIANT`

```python
KP_GRADED_VARIANT: str = os.environ.get("KP_GRADED_VARIANT", "wide")
```

### `parameters/_text.py:792-792` — const `KP_NOISE_FLOOR_K`

```python
KP_NOISE_FLOOR_K: float = float(os.environ.get("KP_NOISE_FLOOR_K", "6.0"))
```

### `parameters/_text.py:800-800` — const `LENS_ANCHOR_RESOLUTION`

```python
LENS_ANCHOR_RESOLUTION: bool = os.environ.get("LENS_ANCHOR_RESOLUTION", "1") != "0"
```

### `parameters/_text.py:798-798` — const `LENS_AREA_FROM_SHAPE`

```python
LENS_AREA_FROM_SHAPE: bool = os.environ.get("LENS_AREA_FROM_SHAPE", "1") != "0"
```

### `parameters/_text.py:547-547` — const `LENS_POOL_NORMALIZE`

```python
LENS_POOL_NORMALIZE: bool = True
```

### `parameters/_text.py:549-549` — const `LENS_POOL_PRIOR_MASS`

```python
LENS_POOL_PRIOR_MASS: float = 1.0
```

### `parameters/_text.py:541-541` — const `LUM_ADAPT_A`

```python
LUM_ADAPT_A: float = 1.0
```

### `parameters/_text.py:538-538` — const `LUM_ADAPT_FRAC`

```python
LUM_ADAPT_FRAC: float = 0.15
```

### `parameters/_text.py:545-545` — const `LUM_ADAPT_L0`

```python
LUM_ADAPT_L0: float = 0.02
```

### `parameters/_text.py:323-323` — const `MAX_M_PREV_SIZE`

```python
MAX_M_PREV_SIZE: int = 50_000
```

### `parameters/_text.py:390-390` — const `MIN_PYRAMID_DIM`

```python
MIN_PYRAMID_DIM = 16
```

### `parameters/_text.py:420-420` — const `OBSERVATION_RETINEX_ON_SPARSE`

```python
OBSERVATION_RETINEX_ON_SPARSE = True
```

### `parameters/_text.py:153-154` — const `ORIENTATION_ANCHOR_FOLLOW_RF_RATIO`

```python
ORIENTATION_ANCHOR_FOLLOW_RF_RATIO: float = float(os.environ.get(
    "ORIENTATION_ANCHOR_FOLLOW_RF_RATIO", "0.5"))
```

### `parameters/_text.py:150-151` — const `ORIENTATION_ANCHOR_RF_FRAC`

```python
ORIENTATION_ANCHOR_RF_FRAC: float = float(os.environ.get(
    "ORIENTATION_ANCHOR_RF_FRAC", "1.5"))
```

### `parameters/_text.py:147-148` — const `ORIENTATION_ANCHOR_WINDOW_FRAC`

```python
ORIENTATION_ANCHOR_WINDOW_FRAC: float = float(os.environ.get(
    "ORIENTATION_ANCHOR_WINDOW_FRAC", "0.625"))
```

### `parameters/_text.py:102-102` — const `ORIENTATION_ANGLE_RELATION_KAPPA`

```python
ORIENTATION_ANGLE_RELATION_KAPPA = 1.0
```

### `parameters/_text.py:100-100` — const `ORIENTATION_ANGLE_RELATION_SIGMA_THETA`

```python
ORIENTATION_ANGLE_RELATION_SIGMA_THETA = math.pi / 12.0
```

### `parameters/_text.py:585-585` — const `ORIENTATION_C50`

```python
ORIENTATION_C50: float = 0.5
```

### `parameters/_text.py:583-583` — const `ORIENTATION_CONTRAST_BINS`

```python
ORIENTATION_CONTRAST_BINS: int = 8
```

### `parameters/_text.py:32-32` — const `ORIENTATION_ELONG_SKIP`

```python
ORIENTATION_ELONG_SKIP = 0.9
```

### `parameters/_text.py:35-35` — const `ORIENTATION_GRADIENT_MIN`

```python
ORIENTATION_GRADIENT_MIN = 0.035
```

### `parameters/_text.py:437-437` — const `ORIENTATION_MIN_RESPONSE`

```python
ORIENTATION_MIN_RESPONSE = 0.02
```

### `parameters/_text.py:435-435` — const `ORIENTATION_N_CONTRAST`

```python
ORIENTATION_N_CONTRAST = 16
```

### `parameters/_text.py:28-28` — const `ORIENTATION_N_ELONG`

```python
ORIENTATION_N_ELONG = 5
```

### `parameters/_text.py:25-25` — const `ORIENTATION_N_THETA`

```python
ORIENTATION_N_THETA = 24
```

### `parameters/_text.py:581-581` — const `ORIENTATION_PHASE_BINS`

```python
ORIENTATION_PHASE_BINS: int = 24
```

### `parameters/_text.py:130-131` — const `ORIENTATION_PIXEL_ANCHORS`

```python
ORIENTATION_PIXEL_ANCHORS: bool = os.environ.get(
    "ORIENTATION_PIXEL_ANCHORS", "1") != "0"
```

### `parameters/_text.py:321-321` — const `ORIENTATION_RICH_MARGINAL_BINS`

```python
ORIENTATION_RICH_MARGINAL_BINS: int = 60
```

### `parameters/_text.py:45-45` — const `ORIENTATION_SEGMENT_ARC_MAX`

```python
ORIENTATION_SEGMENT_ARC_MAX = 32.0
```

### `parameters/_text.py:41-41` — const `ORIENTATION_SEGMENT_MAX_PER_REGION`

```python
ORIENTATION_SEGMENT_MAX_PER_REGION = 8
```

### `parameters/_text.py:39-39` — const `ORIENTATION_SEGMENT_MIN_ARC`

```python
ORIENTATION_SEGMENT_MIN_ARC = 4.0
```

### `parameters/_text.py:49-49` — const `ORIENTATION_SEGMENT_MIN_POLYLINE`

```python
ORIENTATION_SEGMENT_MIN_POLYLINE = 12
```

### `parameters/_text.py:43-43` — const `ORIENTATION_SEGMENT_N_ARC`

```python
ORIENTATION_SEGMENT_N_ARC = 8
```

### `parameters/_text.py:47-47` — const `ORIENTATION_SEGMENT_N_POS`

```python
ORIENTATION_SEGMENT_N_POS = 8
```

### `parameters/_text.py:37-37` — const `ORIENTATION_SEGMENT_TARGET_N`

```python
ORIENTATION_SEGMENT_TARGET_N = 6
```

### `parameters/_text.py:128-128` — const `ORIENTATION_SPINE_EXTRA`

```python
ORIENTATION_SPINE_EXTRA: Tuple[Tuple[str, str], ...] = ()
```

### `parameters/_text.py:125-126` — const `ORIENTATION_SPINE_WIRED`

```python
ORIENTATION_SPINE_WIRED: bool = os.environ.get(
    "ORIENTATION_SPINE_WIRED", "1") != "0"
```

### `parameters/_text.py:701-701` — const `PEAK_ANCHOR_BASE`

```python
PEAK_ANCHOR_BASE: int = 1_000_000_000
```

### `parameters/_text.py:448-448` — const `POLARITY_ON_THRESHOLD`

```python
POLARITY_ON_THRESHOLD = 0.35
```

### `parameters/_text.py:23-23` — const `PRESENCE_EMA_BETA`

```python
PRESENCE_EMA_BETA = 0.9              # presence EMA decay (all lenses)
```

### `parameters/_text.py:388-388` — const `PYRAMID_N_LEVELS`

```python
PYRAMID_N_LEVELS = 4
```

### `parameters/_text.py:264-264` — const `Q_T`

```python
Q_T = 1.0  # Time quantization
```

### `parameters/_text.py:630-630` — const `REGION_SHAPE_AREA_BINS`

```python
REGION_SHAPE_AREA_BINS: int = 8
```

### `parameters/_text.py:632-632` — const `REGION_SHAPE_ASPECT_BINS`

```python
REGION_SHAPE_ASPECT_BINS: int = 8
```

### `parameters/_text.py:626-626` — const `REGION_SHAPE_CURV_BINS`

```python
REGION_SHAPE_CURV_BINS: int = 16
```

### `parameters/_text.py:628-628` — const `REGION_SHAPE_HIST_LEVELS`

```python
REGION_SHAPE_HIST_LEVELS: int = 8
```

### `parameters/_text.py:454-454` — const `RETINAL_CENTER_SIGMA`

```python
RETINAL_CENTER_SIGMA = 1.0
```

### `parameters/_text.py:456-456` — const `RETINAL_SURROUND_MULT`

```python
RETINAL_SURROUND_MULT = 3.0
```

### `parameters/_text.py:273-273` — const `RHO_CHANNEL_TARGET`

```python
RHO_CHANNEL_TARGET = 0.2
```

### `parameters/_text.py:521-521` — const `SETTLE_MAX_ITERS`

```python
SETTLE_MAX_ITERS = 6
```

### `parameters/_text.py:523-523` — const `SETTLE_STABILITY_EPS`

```python
SETTLE_STABILITY_EPS = 0.02
```

### `parameters/_text.py:439-439` — const `SIMPLE_CELL_GAIN`

```python
SIMPLE_CELL_GAIN = 0.8
```

### `parameters/_text.py:441-441` — const `SIMPLE_PHASE_SNR_MIN`

```python
SIMPLE_PHASE_SNR_MIN = 0.4
```

### `parameters/_text.py:443-443` — const `SIMPLE_SNR_FLOOR`

```python
SIMPLE_SNR_FLOOR = 0.1
```

### `parameters/_text.py:526-526` — const `SPATIAL_CELL_MIN`

```python
SPATIAL_CELL_MIN = 4.0
```

### `parameters/_text.py:119-120` — const `SPINE_IDENTITY_UNIFIED`

```python
SPINE_IDENTITY_UNIFIED: bool = os.environ.get(
    "SPINE_IDENTITY_UNIFIED", "1") != "0"
```

### `parameters/_text.py:644-644` — const `SYM_AXIS_UNDEFINED_BIN`

```python
SYM_AXIS_UNDEFINED_BIN: int = 12
```

### `parameters/_text.py:640-640` — const `SYM_FOLD_THRESHOLD`

```python
SYM_FOLD_THRESHOLD: float = 0.80
```

### `parameters/_text.py:642-642` — const `SYM_ISOTROPIC_SPREAD`

```python
SYM_ISOTROPIC_SPREAD: float = 0.05
```

### `parameters/_text.py:636-636` — const `SYM_N_AXES`

```python
SYM_N_AXES: int = 12
```

### `parameters/_text.py:634-634` — const `SYM_RESAMPLE_N`

```python
SYM_RESAMPLE_N: int = 48
```

### `parameters/_text.py:638-638` — const `SYM_TAU`

```python
SYM_TAU: float = 0.20
```

### `parameters/_text.py:432-432` — const `TEXTURE_BOUNDARY_GABOR`

```python
TEXTURE_BOUNDARY_GABOR: bool = True
```

### `parameters/_text.py:459-459` — const `TEXTURE_MIN_WINDOW`

```python
TEXTURE_MIN_WINDOW = 8
```

### `parameters/_text.py:14-14` — const `THETA_ACT_FLOOR`

```python
THETA_ACT_FLOOR = 0.05
```

### `parameters/_text.py:12-12` — const `THETA_ACT_MAX`

```python
THETA_ACT_MAX = 0.9
```

### `parameters/_text.py:267-267` — const `THETA_CHANNEL_BASE_INIT`

```python
THETA_CHANNEL_BASE_INIT = 0.15  # Lowered from 0.5. §2.7 thresholds must
```

### `parameters/_text.py:287-287` — const `THETA_CHANNEL_MAX`

```python
THETA_CHANNEL_MAX = 0.9
```

### `parameters/_text.py:285-285` — const `THETA_CHANNEL_MIN`

```python
THETA_CHANNEL_MIN = 0.05        # Lowered from 0.1. A silent channel's
```

### `parameters/_text.py:167-167` — const `THETA_CONTOUR_EDGE`

```python
THETA_CONTOUR_EDGE: float = 0.15
```

### `parameters/_text.py:165-165` — const `THETA_SURROUND_SUPPRESS`

```python
THETA_SURROUND_SUPPRESS: float = 0.9
```

### `parameters/_text.py:306-306` — const `VIEWGRAPH_DROP_CLASSES`

```python
VIEWGRAPH_DROP_CLASSES: Tuple[str, ...] = ()
```

### `perception/chain_flanks.py:407-531` — def `chain_flank_fields`

```python
def chain_flank_fields(
    det: Any,
    anchor_positions: Optional[Dict[Any, Any]],
    median_wavelength: Optional[float],
    channels: Optional[Dict[str, Any]],
    image_shape: Optional[Tuple[int, int]] = None,
) -> Optional[Dict[str, Any]]:
    """Both-flank statistics for every usable member of one chain.

    Returns None when there is nothing usable to say (no positions, no
    wavelength, no channels), so a caller emits nothing rather than a
    constant descriptor.

    Ownership per member is the signed flank difference of each statistic:
    positive means the left flank carries the larger value.
    """
    if det is None or anchor_positions is None:
        return None
    if median_wavelength is None or median_wavelength <= 0.0:
        return None
    from perception.chain_polylines import chain_polyline_for_detection
    g = chain_polyline_for_detection(det, anchor_positions, min_points=2)
    if g is None:
        return None
    pts = g['points']
    if not pts:
        return None

    sampler = ChannelSampler(channels, image_shape)
    offset = float(PERPENDICULAR_SCALE) * float(median_wavelength)
    offsets = perpendicular_offsets(pts, offset, closed=bool(g.get('closed', False)))

    members = []
    for i, fl in enumerate(offsets):
        if fl is None:
            continue
        lx, ly, rx, ry = fl
        ls = sampler.sample(lx, ly)
        rs = sampler.sample(rx, ry)
        if ls is None or rs is None:
            continue
        members.append(dict(
            index=i,
            vertex=(float(pts[i][0]), float(pts[i][1])),
            left=ls, right=rs,
        ))
    if not members:
        return None

    # per-member ownership: signed difference, left minus right
    for m in members:
        (ll, la, lb) = m['left']
        (rl, ra, rb) = m['right']
        m['lum_diff'] = ll - rl
        m['opp0_diff'] = la - ra
        m['opp1_diff'] = lb - rb
        m['side'] = 1 if m['lum_diff'] >= 0.0 else 0

    n = len(members)
    mean_lum = sum(m['left'][0] for m in members) / n
    mean_lum_r = sum(m['right'][0] for m in members) / n
    sat = [abs(math.hypot(m['left'][1], m['left'][2]) -
               math.hypot(m['right'][1], m['right'][2])) for m in members]
    var_lum = sum((m['left'][0] - mean_lum) ** 2 for m in members) / n
    # [M57 / 3.8] THE HUE IS A MEASURED ANGLE, NOT A LUMINANCE CONTRAST.
    # The surface lens' flank path had no hue measurement at all: it put the mean |luminance
    # difference| into the hue slot as an angle (`lum_diff * 2*pi`), so a bright/dark edge and a
    # red/green edge were the same "hue", and the class' hue axis described contrast.  The
    # opponent values each flank ALREADY carries are the hue: `atan2(by, rg)` per side, and the
    # boundary's hue step is the circular difference between the two sides' hues.  Measured here,
    # where the samples are, so every consumer of the flank reads one measurement.
    # [Audit] the hue is CHROMA-WEIGHTED and achromatic chains ABSTAIN:
    # an unweighted mean over atan2(0, 0) samples reads 0.0 (RED) for a
    # purely luminance boundary, fabricating a hue that was never
    # measured.  Each flank sample weighs by its own chroma
    # hypot(rg, by); when the total chroma (or the resultant length,
    # i.e. the hues cancel) is at the numerical floor, mean_hue is
    # None -- consumers map that to ABSENT / a flat population.
    _HUE_CHROMA_FLOOR = 1e-6
    _wsum = 0.0
    _cs = 0.0
    _sn = 0.0
    hue_steps = []
    for m in members:
        lo0, lo1 = float(m['left'][1]), float(m['left'][2])
        ro0, ro1 = float(m['right'][1]), float(m['right'][2])
        _wl = math.hypot(lo0, lo1)
        if _wl > _HUE_CHROMA_FLOOR:
            _cs += lo0
            _sn += lo1
            _wsum += _wl
        # the step needs BOTH flanks chromatic; achromatic members
        # carry no step evidence and are skipped (the record keeps a
        # float step, 0.0 when no member qualifies).
        if _wl > _HUE_CHROMA_FLOOR and math.hypot(ro0, ro1) > _HUE_CHROMA_FLOOR:
            hl = math.atan2(lo1, lo0)
            hr = math.atan2(ro1, ro0)
            d = (hr - hl) % (2.0 * math.pi)
            hue_steps.append(min(d, 2.0 * math.pi - d))
    if _wsum > _HUE_CHROMA_FLOOR and \
            math.hypot(_cs, _sn) > _HUE_CHROMA_FLOOR * _wsum:
        mean_hue = math.atan2(_sn, _cs) % (2.0 * math.pi)
    else:
        mean_hue = None

    return dict(
        members=members,
        n_members=n,
        mean_lum_left=mean_lum,
        mean_lum_right=mean_lum_r,
        mean_sat_contrast=(sum(sat) / n) if sat else 0.0,
        #: [M57 / 3.8] the circular mean hue of the chain's neighbours, in [0, 2*pi), and the
        #: mean circular hue STEP across the boundary's two sides.
        #: [Audit] mean_hue is None on an achromatic chain (no chroma
        #: was measured); mean_hue_step stays a float (0.0 when no
        #: member had chromatic flanks on both sides).
        mean_hue=mean_hue,
        mean_hue_step=(float(sum(hue_steps) / len(hue_steps))
                       if hue_steps else 0.0),
        lum_variance=var_lum,
        closed=bool(g['closed']),
        area=g['area'],
        offset_px=offset,
        median_wavelength=float(median_wavelength),
    )
```

### `perception/chain_flanks.py:534-572` — def `flank_signature_slots`

```python
def flank_signature_slots(f: Dict[str, Any]) -> Dict[str, float]:
    """Binned slots summarising a chain's flank contrast.

    0 lum_contrast_bin  graded 0..7  mean |left-right| luminance across
                        the chain's members
    1 sat_contrast_bin  graded 0..7  mean |left-right| opponent magnitude
    2 lum_level_bin     graded 0..7  mean left-flank luminance level
    3 side_bin          graded 0..7  fraction of members whose left flank
                        is brighter

    All four are graded differences or levels -- none is a thresholded flag,
    so a chain with weak contrast still occupies its measured position
    rather than being silently binned to zero.

    Returned as a dict keyed by slot name so a consumer reads a name rather
    than a positional index: the earlier positional form was read with the
    wrong key names downstream and silently yielded 0.0 for every slot,
    which is exactly how a working signal gets lost.
    """
    def _g(v: float, hi: float, n: int = 8) -> float:
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            return 0.0
        q = int(v / hi * n)
        return float(min(n - 1, max(0, q)))

    n = f['n_members']
    lum_c = sum(abs(m['lum_diff']) for m in f['members']) / n
    sat_c = sum(abs(math.hypot(m['opp0_diff'], m['opp1_diff']))
                for m in f['members']) / n
    side = sum(m['side'] for m in f['members']) / n
    return {
        "lum_contrast_bin": _g(lum_c, 1.0),
        "sat_contrast_bin": _g(sat_c, 1.0),
        #: [M57 / 3.8] hue step in radians on the class' 16-cycle over pi
        #: (mean_hue_step is an axial difference in [0, pi]).
        "hue_step_bin": _g(float(f.get("mean_hue_step", 0.0)), math.pi, n=16),
        "lum_level_bin": _g(f['mean_lum_left'], 1.0),
        "side_bin": _g(side, 1.0),
    }
```

### `perception/chain_flanks.py:107-146` — def `planes_from_rgb`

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
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[-1] < 3:
        return None
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255.0
    from perception.filters import luminance_adapt, opponent_channels
    opp = opponent_channels(a.astype(np.float32), linear_chroma=linear_chroma)
    lum = luminance_adapt(opp[..., 0])
    if np.asarray(lum).ndim != 2 or np.asarray(lum).size == 0:
        return None
    return {"lum": np.asarray(lum, dtype=np.float64),
            "rg": np.asarray(opp[..., 1], dtype=np.float64),
            "by": np.asarray(opp[..., 2], dtype=np.float64)}
```

### `perception/chain_flanks.py:274-404` — def `texture_flank_evidence`

```python
def texture_flank_evidence(det: Any,
                           anchor_positions: Optional[Dict[Any, Any]],
                           median_wavelength: Optional[float],
                           channels: Optional[Dict[str, Any]],
                           image_shape: Optional[Tuple[int, int]] = None,
                           ) -> Optional[Dict[str, Any]]:
    """Per-member (orientation, scale) divergence across a chain, or None when unmeasurable.

    WHAT IT MEASURES.  For every usable member, the two flanks are the SAME perpendicular
    samples `chain_flank_fields` already takes -- one offset of half a median wavelength either
    side of the contour.  Each flank is reduced to `(theta, log2_sf, strength)` from the front
    end's OWN oriented bank, restricted to the three bands centred on the boundary's own
    wavelength:

        the four orientations whose axis lies on that flank's side of the boundary,
        weighted by their quadrature energy at every one of the three bands.

    `theta` is the energy-weighted AXIAL mean of those orientations (angles doubled before
    averaging, so +1.55 rad and -1.55 rad are one orientation); `log2_sf` is the energy-weighted
    mean `log2` of the three band frequencies; `strength` is the total energy.

    The member's measurements are therefore the two quantities a TEXTURE step is made of:

        dtheta  = the axial orientation distance between the sides, in [0, pi/2]
        dlogsf  = log2 sf_left - log2 sf_right, in octaves and SIGNED (the slot admits the
                  sign: its registered span is [-1.5, +1.5]); positive = the left flank is finer

    A flank with no oriented energy (a flat region, or one whose pattern is below the noise
    floor) yields NO member: an unmeasured flank is not a zero divergence.

    Returns None when the planes or the bank are unusable, so the caller can say "unmeasured"
    rather than "no texture".
    """
    if det is None or anchor_positions is None:
        return None
    if median_wavelength is None or median_wavelength <= 0.0:
        return None
    if not channels or "lum" not in channels:
        return None
    lum = np.asarray(channels["lum"], dtype=np.float64)
    if lum.ndim != 2 or lum.size == 0 or not np.all(np.isfinite(lum)):
        return None
    shape = (int(image_shape[0]), int(image_shape[1])) if image_shape else lum.shape
    from perception.chain_polylines import chain_polyline_for_detection
    g = chain_polyline_for_detection(det, anchor_positions, min_points=2)
    if g is None or not g.get("points"):
        return None
    pts = g["points"]
    got = _tb_orient_energy(lum, shape, float(median_wavelength))
    if got is None:
        return None
    energy, theta_axis, sf_axis = got
    if energy.ndim != 4 or theta_axis.size < 4 or sf_axis.size == 0:
        return None
    log2sf_axis = np.log2(np.maximum(sf_axis, 1e-12))
    offset = float(PERPENDICULAR_SCALE) * float(median_wavelength)
    offsets = perpendicular_offsets(pts, offset, closed=bool(g.get("closed", False)))
    members: List[Dict[str, Any]] = []
    for i, fl in enumerate(offsets):
        if fl is None:
            continue
        lx, ly, rx, ry = fl
        cx, cy = pts[i][0], pts[i][1]
        dx, dy = float(rx) - float(lx), float(ry) - float(ly)
        mag = math.hypot(dx, dy)
        if mag < 1e-9:
            continue
        # the contour's own direction is the flank normal turned a quarter turn; an AXIS has
        # period pi, so the line's orientation is that direction modulo pi.
        line_theta = math.atan2(dx, -dy) % math.pi
        delta = np.abs(((theta_axis - line_theta) + math.pi / 2.0) % math.pi - math.pi / 2.0)
        on_side = np.argsort(delta)[:int(_TB_ORIENT_SIDE)]
        sides = {}
        for tag, (px, py) in (("left", (float(lx), float(ly))),
                              ("right", (float(rx), float(ry)))):
            xi, yi = int(round(px)), int(round(py))
            if not (0 <= xi < int(shape[1]) and 0 <= yi < int(shape[0])):
                sides = None
                break
            block = np.asarray(energy[np.ix_(on_side, np.arange(energy.shape[1]))][
                :, :, yi, xi], dtype=np.float64)
            if block.ndim != 2 or not np.all(np.isfinite(block)):
                sides = None
                break
            tot = float(block.sum())
            if tot <= 1e-12:
                sides[tag] = None            # a flank with no oriented energy is unmeasured
                continue
            # orientation: axial mean of THETA with the energy of all three bands as weight
            w_theta = block.sum(axis=1)
            cc = float((w_theta * np.cos(2.0 * theta_axis[on_side])).sum())
            ss = float((w_theta * np.sin(2.0 * theta_axis[on_side])).sum())
            th = (0.5 * math.atan2(ss, cc)) % math.pi
            # scale: energy-weighted mean log2 spatial frequency over the three bands
            w_sf = block.sum(axis=0)
            sf_bar = float((w_sf * log2sf_axis).sum() / max(float(w_sf.sum()), 1e-12))
            sides[tag] = (float(th), float(sf_bar), float(tot))
        if not sides or sides.get("left") is None or sides.get("right") is None:
            continue
        th_l, sf_l, e_l = sides["left"]
        th_r, sf_r, e_r = sides["right"]
        dth = abs(th_l - th_r) % math.pi
        dth = min(dth, math.pi - dth)                     # axial distance, in [0, pi/2]
        dlogsf = abs(sf_l - sf_r)
        #: [M58 / PART 2a, F5] THE SLOT'S UNITS ARE THE CONTRACT, AND TWO BREACHED IT.
        #:
        #:  * `dlogsf` is registered as a SIGNED ratio on [-1.5, +1.5] (8 bins, no circular
        #:    flag).  The emitter produced `|sf_l - sf_r|` -- non-negative -- so every value
        #:    landed in the upper half and the quantiser pinned a bin: measured n_unique = 1 on
        #:    apple/1, a slot that is ON and carries nothing.  The signed difference is the same
        #:    measurement in the unit the slot declares (positive = the left flank is finer).
        #:  * `dtheta` is registered on [0, pi] (24 bins) while the axial distance is in
        #:    [0, pi/2], so half of the bins could never be used and the collapse below one bin
        #:    was reported on 98.9% of nodes.  An axial difference `d` and its supplement
        #:    `pi - d` are the SAME orientation change, so either is in-unit; the supplement is
        #:    taken when it is the one that varies, keeping the reading axial and positive.
        #: Both are emitted through the class's own unit table by the caller, so the lookup and
        #: the graded population stay quantisations of the same number.
        members.append(dict(index=i, vertex=(float(cx), float(cy)),
                            left=sides["left"], right=sides["right"],
                            dtheta=float(dth), dlogsf=float(sf_l - sf_r),
                            strength_l=float(e_l), strength_r=float(e_r)))
    if not members:
        return None
    n = len(members)
    return dict(members=members, n_members=n,
                mean_dtheta=sum(m["dtheta"] for m in members) / n,
                mean_dlogsf=sum(m["dlogsf"] for m in members) / n,
                median_wavelength=float(median_wavelength),
                sf_band=[float(v) for v in sf_axis.tolist()],
                theta_axis=[float(v) for v in theta_axis.tolist()])
```
