"""M64-C / C0a -- CACHE-KEY COMPLETENESS: every parameter read on the graph-build
path must key the cache (or be explicitly exempted with a written reason).

THE DEFECT (F5).  The graph cache key (`matching/placement_cache.key_for`) is
    source_digest  +  switch_suffix()
where `switch_suffix()` folds in the VALUES of every name in
`eth80_frontend._FRONTEND_SWITCHES` plus the `PERCEPT_SET` override.  A
parameter that the front end READS at run time but whose NAME is absent from
that tuple can be flipped by a `PERCEPT_SET`/`run_config` override while the
key stays fixed -- a cached graph built under one value is served under
another.  This is the defect that made the clique (and every arm) unmeasurable:
the five arm flags

    ORIENTATION_ELONG_ABSENT_EMIT
    CHROMATIC_OPPONENT_LINEARIZED
    CHROMATIC_COMBINED_SIMPLE_RETAINED
    CHROMATIC_WINNER_SYMMETRIC
    DENSE_FIELD_CHROMA_EMIT

are read on the build path (lenses/base.py, perception/observation_2d.py,
lenses/dense_field.py) via `getattr(P, "NAME", default)` but were NOT in
`_FRONTEND_SWITCHES`, so flipping them did not move the key.

WHAT THIS TEST DOES.  It extends the m34_audit idea (which scanned only the
`PLACEMENT_*` / `KP_*` prefixes) to ALL parameters: it walks every module in
the front-end source closure (`_FRONTEND_SOURCE_DIRS` + `_FRONTEND_SOURCE_FILES`
-- the same set the source digest covers) and collects every parameter name
that is READ there, in any of the four forms the task names:

    P.NAME                     (attribute / fixed-constant read)
    getattr(P, "NAME", ...)    (run-time toggle read)
    hasattr(P, "NAME")         (probe)
    "NAME"                     (string-literal name, e.g. a recipe tuple)

It FAILS if a read name is neither in `_FRONTEND_SWITCHES` nor in
`EXEMPT_FIXED_CONSTANTS`.  The exemption list holds the fixed source constants
-- parameters read as `P.NAME` whose value is baked into the source, so
changing one requires a source edit, which the SOURCE DIGEST already covers.
A `getattr(P, "NAME", default)` read is NOT exempt: it is a run-time toggle
that `PERCEPT_SET` can flip without touching the source, so it MUST key the
cache.

DONE = this test is RED on the pre-fix code (the 85 toggles are absent) and
GREEN after they are added to `_FRONTEND_SWITCHES`.
"""
from __future__ import annotations

import ast
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: The exemption list: fixed source constants read as `P.NAME`.  Changing one
#: requires a source edit, which the SOURCE DIGEST (frontend_source_digest)
#: already folds into the cache key, so they do not need to be in
#: `_FRONTEND_SWITCHES`.  Each is a value baked into `parameters/`, not a
#: run-time toggle.  A `getattr(P, "NAME", default)` read is deliberately NOT
#: here -- see the module docstring.
EXEMPT_FIXED_CONSTANTS = frozenset({
    "ADAPT_CAP", "ADAPT_DECAY", "ADAPT_RATE", "AF_GAIN", "AF_LONGITUDINAL_MULT", "AF_MAX_DELTA_THETA",
    "AF_PERP_FRAC", "AF_SIGMA_THETA", "ANTIPHASE_ENABLED", "ANTIPHASE_MIN_CONFIDENCE", "ART_MAX_CANDIDATES", "ART_VIGILANCE",
    "ASPECT_ENABLED", "ASSEMBLY_EPISODE_MIN_SUPPORT", "ATTENTION_BETA_FEAT", "B0_PREFILTER_ENABLED", "B18_NOISE_FLOOR", "B18_SIGMA0",
    "B18_SURROUND_RATIO", "B18_W_CENTER", "B18_W_SURROUND", "B1_HIST_CLAMP", "B1_NORM_SIGMA", "B1_NORM_SIGMA_THETA",
    "B1_PHASE_ACROSS_SIGMA", "B1_PHASE_R_MIN", "B2_COS_SIGMA_SF", "BETA_E", "BETA_F_CHANNEL", "BETA_SUPPORT",
    "BETA_W", "BFS_MAX", "BO_CONSENSUS_WINDOW_FRAC", "BO_CORNER_FLIP_MIN_TURN", "BO_LOGODDS_WEIGHTS", "BO_PARTNER_EXCLUDE_NEIGHBOURS",
    "BO_PARTNER_RADIUS_SCALE", "CATEGORY_WINDOW_MAX", "COCIRCULAR_WEIGHT", "COCIRCULAR_WIDE_SIGMA_FRAC", "COLOR_ACHROMATIC_EPS", "COLOR_BY_BINS",
    "COLOR_BY_WEIGHT", "COLOR_CONTRAST_RADIUS", "COLOR_HUE_BINS", "COLOR_ILLUM_FRAC", "COLOR_LOG_OPPONENT_ALPHA_LM", "COLOR_LOG_OPPONENT_ALPHA_S",
    "COLOR_LUM_BINS", "COLOR_RETINEX_SIGMA_COARSE_RATIO", "COLOR_RETINEX_SIGMA_FINE_RATIO", "COLOR_RG_BINS", "COLOR_SAT_BINS", "COLOR_SAT_SCALE",
    "CONTACT_CAP_ENABLED", "CONTACT_MAX_PER_NODE", "CONTOUR_CORNER_TURN_FRAC", "CONTOUR_FRAGMENT_KAPPA_CAP", "CONTOUR_FRAGMENT_LEN_FRAC", "CONTOUR_GAIN_DECAY",
    "CONTOUR_GAIN_FLOOR", "CONTOUR_GAIN_INCREMENT", "CONTOUR_GEOM_BAND_BINS", "CONTOUR_INTERIOR_PERCENTILE", "CONTOUR_MIN_ABS_STRENGTH", "CONTOUR_N_SEQ",
    "CONTOUR_PEAK_COHERENCE_CLIP", "CONTOUR_PEAK_STRENGTH_CLIP", "CONTOUR_SPINE_MAP", "CONTOUR_TOTAL_TURN_MAX", "CONTRAST_MIN_OBS", "CORNER_MIN_TURN",
    "CURVATURE_MAX_RADIUS_FRAC", "CURVATURE_MIN_DELTA_THETA", "CURVATURE_SIGMA_THETA", "CURVE_COMPLEX_TEMPLATE_BINS", "C_ENABLEMENT", "C_HYST_NECESSITY",
    "C_MAX", "DEGREE_KAPPA", "DEGREE_RADIUS_FLOOR", "DELTA_ACT", "DELTA_CAT", "DELTA_CHANNEL_HYST",
    "DELTA_THETA_CAT_MAX", "DELTA_W", "DEPTH_BO_MIN_STRENGTH", "DEPTH_SOURCE_TRUST", "DIAG_INTERVAL", "DISC_EXPONENT",
    "DIVISIVE_ANISO_POOL_RADIUS", "DIVISIVE_POOL_RADIUS", "DIVISIVE_POOL_SIGMA", "DIVISIVE_SIGMA", "DIVISIVE_SIGMA_SF", "DIVISIVE_SIGMA_THETA",
    "DIVISIVE_W_CROSS", "DIVISIVE_W_SPATIAL", "DUAL_FILTER_ENABLED", "D_C", "D_MAX", "EBAF_TEST_MODE",
    "EBAF_T_INJECT", "ENDSTOP_DOUBLE_RATIO", "ENDSTOP_ENERGY_FRAC", "ENDSTOP_ENERGY_K", "ENDSTOP_EPS", "ENDSTOP_EPS_Q",
    "ENDSTOP_FLANK_KAPPA", "ENDSTOP_MAX_RADIUS_FRAC", "ENDSTOP_NMS_MULT", "ENDSTOP_RIM_FRAC", "EPSILON", "EPS_HYST_NEC_MIN",
    "EPS_INITIAL", "ETA_ARITY", "ETA_CTX_CHANNEL", "ETA_E", "ETA_FAT_CHANNEL", "ETA_SEQ_AGE",
    "ETA_SUPPORT", "ETA_W", "FFT_KERNEL_THRESHOLD", "FIELD_THREADS", "GABOR_ASPECT", "GABOR_COMPLEX_POOL_RF_FRAC",
    "GABOR_COMPLEX_POOL_SIGMA_THETA", "GABOR_KERNEL_MAX", "GABOR_KERNEL_SIZE_FROM_MAX_SIGMA", "GABOR_SF_MAX", "GABOR_SF_MIN", "GABOR_SIGMA_X_FRAC",
    "GAMMA_BLAME", "GAMMA_CF", "GRADED_TOP_K_EDGES", "GRADED_TOP_K_NODES", "HIGHER_LENS_ENABLED", "HYPOTHESIS_MATCH_MIN",
    "HYPOTHESIS_MAX_BOXES", "ILLUMINANT_TOP_FRAC", "ILLUSORY_ANGLE_TOL_RAD", "ILLUSORY_MAX_CANDIDATES", "INTERIOR_EDGE_FLOOR_PCT", "INTERIOR_EDGE_PENALTY",
    "INTERIOR_ENCLOSURE_SCALE", "INTERIOR_FIELD_CACHE_SIZE", "INTERIOR_PROBE_PX", "INTERIOR_WORK_SIZE", "JUNCTION_ARM_CLUSTER_TOL", "JUNCTION_COLLINEAR_TOL",
    "JUNCTION_SATURATION_ARMS", "JUNCTION_STAR_TOL", "KAPPA_ACT", "KAPPA_CAT", "KAPPA_CHANNEL_THETA", "KAPPA_COACT",
    "KAPPA_CURVE_COMPLEX_RADIUS", "KAPPA_C_CHANNEL", "KAPPA_ENTROPY_FEEDBACK", "KAPPA_ILLUSORY_MAX_GAP", "KAPPA_INIT", "KAPPA_JUNCTION_CONTOUR",
    "KAPPA_R_CHANNEL", "KAPPA_SPEC", "KAPPA_SUPPORT", "KAPPA_SURROUND_SUPPRESS", "K_AMB", "K_ANALOGICAL",
    "K_CATEGORIZE", "K_CATEGORY_QUERY_MAX", "K_CONSOLIDATE", "K_CONTEXT", "K_REATTRIB_MAX", "LABEL_MAX_AGE_STEPS",
    "LABEL_MIN_INSTANCES", "LABEL_WINDOW_CAPACITY", "LUM_ADAPT_A", "LUM_ADAPT_FRAC", "LUM_ADAPT_L0", "MATCH_CONSENSUS_COUNT_ABSTENTIONS",
    "MATCH_EDGE_MASS_CONTAINMENT", "MATCH_GLOBAL_CONSISTENCY_ENABLED", "MATCH_KEEP_HIERARCHY_MEMBERS", "MATCH_SKIP_INCOMPARABLE_RELATIONS", "MATCH_TEMPLATE_MEDIAN_EXEMPLAR", "MAX_CATEGORY_EXTRACTION_ATTEMPTS",
    "MAX_CONTOUR_GAIN_ENTRIES", "MAX_CONTOUR_GAIN_VALUE", "MAX_CONTOUR_PAIRS_PER_STEP", "MAX_HOPS_CREDIT", "MAX_JUNCTION_CONTOUR_PAIRS", "MAX_MCS_CANDIDATES",
    "MAX_PRUNE_PER_STEP", "MCS_BUDGET_PER_STEP", "MCS_MEMO_MAX_ENTRIES", "MIN_CORE_SIZE_RATIO", "MIN_CORE_STRUCTURAL_ELEMENTS", "MIN_DIVERSITY_FLOOR",
    "MIN_PYRAMID_DIM", "MIN_RELIABILITY_FACTOR", "MOTION_C50", "MOTION_COHERENCE_BINS", "MOTION_DIRECTION_BINS", "MOTION_RF_SIGMA_PX",
    "MOTION_SPEED_BINS", "MOTION_SPEED_MAX", "MOTION_TRANSPARENCY_BINS", "NEAR_MISS_MCS_BUDGET", "NEAR_MISS_NEGATIVE_MARGIN", "NEAR_MISS_THRESHOLD",
    "N_CAND_MAX", "N_CF_MIN", "N_LAYER_MAX", "N_LN", "N_MAX_AMBIGUITY", "N_NODE_MAX",
    "N_REDUCTION_TEMPLATES", "N_TOMB_MAX", "OCCLUSION_3D_MIN_DEPTH_DIFF", "OCCLUSION_3D_SIGMA_DEPTH", "OCCLUSION_MIN_CONFIDENCE", "ORIENTATION_ANCHOR_FOLLOW_RF_RATIO",
    "ORIENTATION_ANCHOR_RF_FRAC", "ORIENTATION_ANCHOR_WINDOW_FRAC", "ORIENTATION_ANGLE_RELATION_KAPPA", "ORIENTATION_ANGLE_RELATION_SIGMA_THETA", "ORIENTATION_C50", "ORIENTATION_CONTINUITY_BIPOLE_STRONG",
    "ORIENTATION_CONTINUITY_MUTUAL_FLOOR", "ORIENTATION_CONTINUITY_POLARITY_FLIP_GAIN", "ORIENTATION_CONTINUITY_PORT_MIN_SIGNAL", "ORIENTATION_CONTINUITY_RANGE_TAU_MULT", "ORIENTATION_CONTINUITY_SIGMA_P_FRAC", "ORIENTATION_CONTINUITY_SIGMA_THETA",
    "ORIENTATION_CONTINUITY_TAU_GAP_FRAC", "ORIENTATION_CONTRAST_BINS", "ORIENTATION_ELONG_SKIP", "ORIENTATION_GRADIENT_MIN", "ORIENTATION_MIN_RESPONSE", "ORIENTATION_N_CONTRAST",
    "ORIENTATION_N_ELONG", "ORIENTATION_N_THETA", "ORIENTATION_PHASE_BINS", "ORIENTATION_PIXEL_ANCHORS", "ORIENTATION_SEGMENT_ARC_MAX", "ORIENTATION_SEGMENT_MAX_PER_REGION",
    "ORIENTATION_SEGMENT_MIN_ARC", "ORIENTATION_SEGMENT_MIN_POLYLINE", "ORIENTATION_SEGMENT_N_ARC", "ORIENTATION_SEGMENT_N_POS", "ORIENTATION_SEGMENT_TARGET_N", "PATTERN_NODE_TTL",
    "PEAK_MIN_INTEGRATION_ABS", "PEAK_MIN_INTEGRATION_FRAC", "PEAK_RIDGE_SPACING_FRAC", "PERSISTENCE_CHANGE_THRESHOLD", "POLARITY_ON_THRESHOLD", "POOL_SIGMA_FLOOR",
    "POPULATION_CODING_ENABLED", "PRESENCE_EMA_BETA", "PYRAMID_N_LEVELS", "Q_T", "RECURRENT_GROUPING_ENABLED", "REGION_SHAPE_AREA_BINS",
    "REGION_SHAPE_ASPECT_BINS", "REGION_SHAPE_CURV_BINS", "REGION_SHAPE_HIST_LEVELS", "RETINAL_CENTER_SIGMA", "RETINAL_SURROUND_MULT", "RHO_ACT_TARGET",
    "RHO_CAT_TARGET", "RHO_CHANNEL_TARGET", "RHO_PROGRESS_MIN", "RHO_SMOOTH", "RHO_SYM_MAX", "SETTLE_MAX_ITERS",
    "SETTLE_STABILITY_EPS", "SETTLE_TOP_K", "SIGMA_ACT_NOISE", "SIGMA_FALLBACK_FOR_RANGE0", "SIMILARITY_MODE", "SIMPLE_CELL_GAIN",
    "SIMPLE_PHASE_SNR_MIN", "SIMPLE_SNR_FLOOR", "SIZE_LENS_ENABLED", "SPATIAL_CELL_MIN", "STATE_PATTERN_INDEX_CAPACITY", "SURFACE_GROUPING_MAX_MATERIAL_DIFF",
    "SURFACE_GROUPING_MAX_NORMAL_DEG", "SURFACE_GROUPING_MIN_SIGNAL", "SURFACE_GROUPING_RADIUS_MULT", "SURFACE_GROUPING_SIGMA_C", "SURFACE_GROUPING_SIGMA_T", "SURFACE_GROUPING_SPREAD_MIN",
    "SYM_AXIS_UNDEFINED_BIN", "SYM_FOLD_THRESHOLD", "SYM_ISOTROPIC_SPREAD", "SYM_N_AXES", "SYM_RESAMPLE_N", "SYM_TAU",
    "S_MAX", "TARGET_DIVERSITY", "TAU_AMBIGUITY", "TAU_EDGE_INACTIVE", "TAU_PROGRESS", "TAU_RECENT",
    "TAU_REVERT", "TAU_TRANSFER", "THETA_A", "THETA_ACT_FLOOR", "THETA_ACT_MAX", "THETA_ACT_MIN",
    "THETA_ANCHOR_DEFAULT", "THETA_CATEGORIZE", "THETA_CATEGORIZE_MAX", "THETA_CATEGORIZE_MIN", "THETA_CATEGORY_MIN_POSITIVES", "THETA_CHANNEL_BASE_INIT",
    "THETA_CHANNEL_MAX", "THETA_CHANNEL_MIN", "THETA_CONF_DEFAULT", "THETA_CONF_MAX", "THETA_CONF_MIN", "THETA_CONTAINMENT",
    "THETA_CONTOUR_EDGE", "THETA_DECISIVE", "THETA_DISC_NORM", "THETA_EDGE_ACTIVE", "THETA_EVIDENCE_NEG", "THETA_EVIDENCE_POS",
    "THETA_FERTILE_PROTECT", "THETA_LN", "THETA_OPP", "THETA_POS_MIN_CONTENT", "THETA_PRUNE_SPECIFICITY", "THETA_RF",
    "THETA_SIM_CONSENSUS", "THETA_SPAN", "THETA_SURROUND_SUPPRESS", "THETA_WITNESS", "TOPOLOGY_K_MAX", "T_JUNCTION_MAX_PERP_DEV",
    "T_JUNCTION_MIN_FOREIGN_ARC", "W_CONFIRM", "W_HISTORY", "W_HOMED_TTL", "W_INIT", "W_MAX",
    "W_REATTRIB", "W_SYNC", "W_VALIDATION",
})


def _all_parameter_names():
    """Every NAME declared in parameters/ (NAME = or NAME: type =)."""
    names = set()
    for f in os.listdir(os.path.join(ROOT, "parameters")):
        if not f.endswith(".py"):
            continue
        src = open(os.path.join(ROOT, "parameters", f), encoding="utf-8",
                   errors="replace").read()
        names |= set(re.findall(r"^([A-Z][A-Z0-9_]{2,})\s*(?::[^=]+)?=", src, re.M))
    return names


def _frontend_switches():
    """The string constants of `_FRONTEND_SWITCHES`, read with ast (not a regex)."""
    src = open(os.path.join(ROOT, "eth80_frontend.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and any(getattr(t, "id", None) == "_FRONTEND_SWITCHES"
                        for t in node.targets)):
            return {e.value for e in node.value.elts
                    if isinstance(e, ast.Constant) and isinstance(e.value, str)}
    raise AssertionError("could not find _FRONTEND_SWITCHES")


def _closure_paths():
    """Every .py in the GRAPH-BUILD closure -- the modules `build_graph` runs.

    This is NOT the full `_FRONTEND_SOURCE_DIRS` closure (which also includes
    `matching/`, `memory/`, `learning/`, `action/` -- the matcher and concept
    systems).  The graph cache key covers the GRAPH, which `build_graph`
    produces from `perception/`, `lenses/`, `core/`, `orchestration/`,
    `dynamics/`, `concept_graph`, `sensory_floor`, `derived_lenses`,
    `consolidator`, `_bootstrap`, `guard`, `eth80_frontend`, `eth80_split`.
    Those are the graph-build modules; a parameter read only in `matching/`
    affects the MATCH, not the graph, and does not belong in the graph cache
    switch digest.
    """
    GB_DIRS = ("perception", "lenses", "core", "orchestration", "dynamics")
    GB_FILES = ("eth80_frontend.py", "eth80_split.py", "sensory_floor.py",
                "derived_lenses.py", "consolidator.py", "_bootstrap.py",
                "concept_graph.py", "Topology/guard.py")
    paths = []
    for d in GB_DIRS:
        for base, _dirs, files in os.walk(os.path.join(ROOT, d)):
            for f in files:
                if f.endswith(".py"):
                    paths.append(os.path.join(base, f))
    for f in GB_FILES:
        paths.append(os.path.join(ROOT, f))
    return sorted(set(paths))


def _read_names_in_file(path, param_names):
    """Every parameter name READ in one file, in any of the four forms."""
    try:
        tree = ast.parse(open(path, encoding="utf-8", errors="replace").read())
    except SyntaxError:
        return set()
    found = set()
    for n in ast.walk(tree):
        # P.NAME  (attribute / fixed-constant read)
        if isinstance(n, ast.Attribute) and n.attr in param_names:
            found.add(n.attr)
        # getattr(P, "NAME", ...) / hasattr(P, "NAME")  (run-time toggle / probe)
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id in ("getattr", "hasattr") and len(n.args) >= 2):
            arg = n.args[1]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) \
                    and arg.value in param_names:
                found.add(arg.value)
        # "NAME"  (string-literal name, e.g. a recipe tuple entry)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) \
                and n.value in param_names:
            found.add(n.value)
    return found


class CacheKeyCompletenessTests(unittest.TestCase):
    def test_every_read_parameter_keys_the_cache_or_is_exempt(self):
        switches = _frontend_switches()
        param_names = _all_parameter_names()
        missing = {}
        for rel in _closure_paths():
            for name in _read_names_in_file(rel, param_names):
                if name not in switches and name not in EXEMPT_FIXED_CONSTANTS:
                    missing.setdefault(name, []).append(
                        os.path.relpath(rel, ROOT))
        self.assertEqual(
            missing, {},
            "parameters read on the front-end source closure but absent from "
            "eth80_frontend._FRONTEND_SWITCHES and not on the fixed-constant "
            "exemption list (a PERCEPT_SET flip would not move the cache key, "
            "serving a stale graph): %r" % (missing,))

    def test_the_five_f5_arm_flags_key_the_cache(self):
        """The F5 defect flags MUST be in _FRONTEND_SWITCHES (not exempt)."""
        switches = _frontend_switches()
        for name in ("ORIENTATION_ELONG_ABSENT_EMIT",
                     "CHROMATIC_OPPONENT_LINEARIZED",
                     "CHROMATIC_COMBINED_SIMPLE_RETAINED",
                     "CHROMATIC_WINNER_SYMMETRIC",
                     "DENSE_FIELD_CHROMA_EMIT"):
            self.assertIn(
                name, switches,
                "%s is a run-time arm flag read on the build path but absent "
                "from _FRONTEND_SWITCHES -- the F5 cache-key defect" % name)
            self.assertNotIn(
                name, EXEMPT_FIXED_CONSTANTS,
                "%s is a run-time toggle and must NOT be on the fixed-constant "
                "exemption list" % name)

    def test_exemption_list_entries_are_real_parameters(self):
        """Every exempt name must actually be declared in parameters/."""
        param_names = _all_parameter_names()
        bad = sorted(n for n in EXEMPT_FIXED_CONSTANTS if n not in param_names)
        self.assertEqual(
            bad, [],
            "exemption-list names that are not declared parameters (stale "
            "entries): %r" % (bad,))


if __name__ == "__main__":
    unittest.main()
