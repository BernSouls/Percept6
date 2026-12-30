### `mechanisms/contracts/registries.py:677-954` — const `POPULATION_SLOTS`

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

### `mechanisms/contracts/registries.py:1859-1859` — const `SLOT_WEIGHT_PRIORS`

```python
SLOT_WEIGHT_PRIORS: Dict[str, Tuple[float, ...]] = {}
```

### `mechanisms/contracts/registries.py:359-407` — def `_verify_circular_ranges`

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

### `mechanisms/contracts/registries.py:1341-1343` — def `b1_class_name`

```python
def b1_class_name(nt: int, nsf: int) -> str:
    """Canonical identifier for B1 hypercolumn population schema."""
    return f"ORIENTATION_RICH_{nt}_{nsf}"
```

### `mechanisms/contracts/registries.py:1414-1464` — def `b1_slot_layout`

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

### `mechanisms/contracts/registries.py:1345-1347` — def `b4_class_name`

```python
def b4_class_name(nt: int, nsf: int) -> str:
    """Canonical identifier for B4 second-order texture schema."""
    return f"TEXTURE_RICH_{nt}_{nsf}"
```

### `mechanisms/contracts/registries.py:1311-1313` — def `get_population_axes`

```python
def get_population_axes(class_name: str) -> Optional[Tuple[PopAxis, ...]]:
    """The declared population layout for a class, or None (bins only)."""
    return POPULATION_AXES.get(class_name)
```

### `mechanisms/contracts/registries.py:38-43` — def `is_absent`

```python
def is_absent(value: Any) -> bool:
    """True when a slot carries the ABSENT marker (no measurement)."""
    try:
        return float(value) == ABSENT
    except (TypeError, ValueError):
        return False
```

### `mechanisms/contracts/registries.py:1125-1130` — def `population_axis`

```python
def population_axis(class_name: str, axis_name: str) -> Optional[PopAxis]:
    """ONE axis of a class, by NAME (None when the class declares none)."""
    for ax in POPULATION_AXES.get(class_name) or ():
        if ax.name == axis_name:
            return ax
    return None
```

### `mechanisms/contracts/registries.py:1069-1085` — def `population_for_bins`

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
    from mechanisms.contracts.population import soft_bump_bins
    return tuple(soft_bump_bins(float(b), ax) for ax, b in zip(axes, bins))
```

### `mechanisms/contracts/registries.py:1133-1156` — def `population_for_slot_value`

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
    from mechanisms.contracts.population import soft_bump_bins
    return soft_bump_bins(population_centre(spec, x), axis)
```

### `mechanisms/contracts/registries.py:1159-1178` — def `population_from_named_vectors`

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

### `mechanisms/contracts/registries.py:1212-1249` — def `population_from_values`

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
    from mechanisms.contracts.population import soft_bump_bins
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

### `mechanisms/contracts/registries.py:1181-1209` — def `population_slot_vector`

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

### `mechanisms/contracts/registries.py:1252-1291` — def `population_values_in_span`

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

### `mechanisms/contracts/registries.py:662-669` — def `quantise`

```python
def quantise(spec: SlotSpec, value: float) -> int:
    """The BINS path for one slot: the bin index the emitter writes.

    Defined as the quantiser applied to the population centre of the
    measured value, so the lookup index and the graded bump can never name
    different bins of the same measurement.
    """
    return bin_at_centre(spec, bin_centre(spec, value))
```

### `mechanisms/contracts/registries.py:1106-1122` — def `slot_axes`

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

### `mechanisms/contracts/registries.py:1299-1308` — def `slot_spec`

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

### `mechanisms/contracts/schema.py:119-119` — const `UNKNOWN`

```python
UNKNOWN: float = -999.0
```

### `mechanisms/contracts/slots.py:325-327` — def `orientation_theta`

```python
def orientation_theta(sig: Any, default: float = 0.0) -> float:
    """The THETA slot of whichever orientation class a signature is."""
    return slot_value(sig, orientation_class(sig), "theta", default=default)
```

### `mechanisms/contracts/slots.py:330-361` — def `orientation_theta_radians`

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

### `mechanisms/contracts/slots.py:155-171` — def `slot_names`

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

### `mechanisms/contracts/slots.py:236-243` — def `slot_slice`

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

### `mechanisms/contracts/slots.py:210-227` — def `slot_value`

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

### `mechanisms/contracts/spatial.py:19-51` — class `SpatialHash`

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

### `mechanisms/contracts/spatial.py:104-107` — def `_pos_dist`

```python
def _pos_dist(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    """Euclidean distance over at most 3 dims (workspace is 2D/3D)."""
    dims = min(len(a), len(b), 3)
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(dims)))
```

### `mechanisms/contracts/types.py:680-810` — class `Detection`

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

### `mechanisms/contracts/types.py:48-127` — class `EdgeType`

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

### `mechanisms/contracts/types.py:335-397` — class `TypedSignature`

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
        from mechanisms.contracts.graded_features import feature_similarity
        return feature_similarity(self, other, base)
```

### `mechanisms/contracts/types.py:665-678` — def `serialize_detection`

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

### `mechanisms/enclosure/interior_field.py:466-535` — def `interior_field_for`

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
        from mechanisms.fixed_features.filters import luminance_adapt, opponent_channels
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

### `mechanisms/enclosure/interior_field.py:374-427` — def `interior_weighted_sample`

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

### caller `mechanisms/orchestrator/runner.py:18-46` (references `DenseField`)

```python

import numpy as np

import mechanisms.fixed_features.frontend as frontend
import mechanisms.similarity_scoring.query_weighting as QW
from mechanisms.geometry_3d.camera_adapter import validate_rotation
import mechanisms.geometry_3d.bundle3d as _bundle3d
import mechanisms.motion_ego_rigidity.dorsal as _dorsal
from mechanisms.channels_placemap.continuity import build_channel_geometries, extract_form_cues
from mechanisms.contracts.contracts import CHANNELS, PlaceMap
from mechanisms.similarity_scoring.correspondence import NoCorrespondence, match_pair
from mechanisms.similarity_scoring.correspondence_score import _unified_channel_sum
from mechanisms.channels_placemap.placemap import build_place_map
from mechanisms.geometry_3d.verify3d import cloud_depth_order_edges, depth_order_agreement, planar_twin, verify_cloud
from mechanisms.fixed_features.local_difference import DenseField

from mechanisms.motion_ego_rigidity.accumulate import Evidence
from mechanisms.attention_memory.adapters import require_frame, verify_anchor
from mechanisms.motion_ego_rigidity.deform import DeformGraph, fit_similarity_2d
from mechanisms.motion_ego_rigidity.ego import EgoRegime, classify_ego_regime, estimate_ego
from mechanisms.motion_ego_rigidity.keyframe import AnchorResult, KeyframeController, PartObs, Ports, Status, TopDownBelief
from mechanisms.motion_ego_rigidity.projectors import Ortho, Pinhole, fit_pose
from mechanisms.motion_ego_rigidity.rigidity import Persist, reference_cov, rigidity_2d_test, rigidity_test, seam_test, perspective_relief_px
import mechanisms.attention_memory.partgraph as _partgraph
from mechanisms.attention_memory.memory_attention import AttentionConfig, AttentionVerdict, MemoryAttention, try_snapshot
from mechanisms.attention_memory.attention_cfg import get_attn
from mechanisms.motion_ego_rigidity.ego_cohort import _ego_similarity_2d, _epoch_order, _founding_cohort
from mechanisms.attention_memory.freeze_witnesses import freeze_enc_contrast, freeze_fg_motion_frac
from mechanisms.attention_memory.provisional_seeds import provisional_seed_points
```

### caller `mechanisms/orchestrator/runner.py:183-211` (references `load_view`)

```python
                      descriptor_version: str = "v1",  # [Part 3] was "v2"
                      prev_geoms: Optional[Mapping[str, Any]] = None,
                      region: Optional[Sequence[float]] = None,
                      support_radius: Optional[float] = None,
                      live_ids: Any = None,
                      coverage_fill: bool = True,  # [Part 4] sole path
                      interior_map: Optional[np.ndarray] = None,
                      ego_sim: Any = None,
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
    try:
        #: [Part 3] fg_mask/gate_candidates_by_fg_mask were v2-only
        #: placemap params, deleted with v2; candidate isolation is
        #: now the tracked graph's job (tracked_view_input keep_ids).
        pm = build_place_map(
            "unused", view_id=view_id, object_id=object_id,
            descriptor_version=descriptor_version,
            view_input=view_input,
```

### caller `mechanisms/orchestrator/runner.py:528-556` (references `coverage`)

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

### caller `scripts/inspect_channels.py:254-282` (references `load_view`)

```python
            cap["edges"], cap["kind_counts"] = geom_edges(
                r.current_geoms, cap.get("idx_of", {}))
        caps[t] = cap
        print(f"[{tag}] capture t={t} fresh={cap['tracked_fresh']} "
              f"belief={cap['belief']['active']}", flush=True)
    return caps, view0, r


def full_build(image, tag, t, tmpdir, z5=False):
    import mechanisms.fixed_features.frontend as frontend
    from mechanisms.channels_placemap.continuity import build_channel_geometries
    from mechanisms.channels_placemap.placemap import build_place_map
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


def _tracked_mode():
    #: [Build Z7a] actual active tracked-build mode name for titles
    #: (was a hardcoded "Z4 tracked map" even under --enable-z5).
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
    import mechanisms.channels_placemap.placemap as PM
    import mechanisms.fixed_features.frontend as FE
    from mechanisms.fixed_features.filters import linear_grey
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
        import mechanisms.fixed_features.frontend as FE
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

### caller `scripts/pc_eval_video.py:374-402` (references `load_view`)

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
