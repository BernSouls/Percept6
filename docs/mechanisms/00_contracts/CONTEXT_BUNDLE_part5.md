### `parameters/_text.py:1-800`

```python
"""Runtime defaults for perception, graph binding and structural matching."""
from __future__ import annotations

import math
import os
from typing import Dict, Optional, Tuple


EPSILON = 1e-9


THETA_ACT_MAX = 0.9

THETA_ACT_FLOOR = 0.05


BETA_W = 0.99  # Spec: β_edge


TAU_EDGE_INACTIVE = 500  # Pruning threshold per edge type


PRESENCE_EMA_BETA = 0.9              # presence EMA decay (all lenses)

ORIENTATION_N_THETA = 24

# Elongation bins over [0, 1].
ORIENTATION_N_ELONG = 5

# Above this elongation (near-circular region), the major axis is
# ill-defined and the lens skips the entity.
ORIENTATION_ELONG_SKIP = 0.9


ORIENTATION_GRADIENT_MIN = 0.035

ORIENTATION_SEGMENT_TARGET_N = 6

ORIENTATION_SEGMENT_MIN_ARC = 4.0

ORIENTATION_SEGMENT_MAX_PER_REGION = 8

ORIENTATION_SEGMENT_N_ARC = 8

ORIENTATION_SEGMENT_ARC_MAX = 32.0

ORIENTATION_SEGMENT_N_POS = 8

ORIENTATION_SEGMENT_MIN_POLYLINE = 12

CHAIN_MIN_POLYLINE = 8

T_JUNCTION_MAX_GAP = 6.0

T_JUNCTION_MAX_PERP_DEV = 0.5

T_JUNCTION_MIN_FOREIGN_ARC = 10.0

CURVATURE_SIGMA_THETA = 0.3

CURVATURE_MIN_DELTA_THETA = 0.05

OCCLUSION_MIN_CONFIDENCE = 0.4


OCCLUSION_3D_SIGMA_DEPTH = 0.20

# All unmeasured priors, not tuned (futurework6.md §Stage 3).
# Per-source trust applied to depth-constraint effective weights before cycle
# invalidation; T-junctions are trusted above border-ownership votes.
DEPTH_SOURCE_TRUST = {"tjunction": 1.0, "border_ownership": 0.5}

DEPTH_BO_MIN_STRENGTH = 0.15

# Pasupathy & Connor object-centred polar fragments: target arc length as a
# fraction of the object envelope radius, and the Menger-curvature clamp.
CONTOUR_FRAGMENT_LEN_FRAC = 0.35

CONTOUR_FRAGMENT_KAPPA_CAP = 8.0


# Angular tolerance: signal falls off as exp(-(Δθ/σ_θ)²), Δθ in radians.
ORIENTATION_CONTINUITY_SIGMA_THETA = 0.3

ORIENTATION_CONTINUITY_SIGMA_P_FRAC = 1.0

# Along-axis gap decay as a multiple of scene L_med.
ORIENTATION_CONTINUITY_TAU_GAP_FRAC = 2.0

ORIENTATION_CONTINUITY_RANGE_TAU_MULT = 2.0      # search radius = this x tau_gap

ORIENTATION_CONTINUITY_PORT_MIN_SIGNAL = 0.05    # floor for a port to count as supported

ORIENTATION_CONTINUITY_MUTUAL_FLOOR = 0.7        # signal factor for non-mutual winners

ORIENTATION_CONTINUITY_BIPOLE_STRONG = 0.4       # sqrt(s_fwd*s_bwd) cut for "strong interior"

ORIENTATION_CONTINUITY_POLARITY_FLIP_GAIN = 1.0  # 1.0 = polarity is slot-only, no signal effect

ORIENTATION_ANGLE_RELATION_SIGMA_THETA = math.pi / 12.0

ORIENTATION_ANGLE_RELATION_KAPPA = 1.0

# SIMILARITY_MODE selects TypedSignature.similarity implementation.
# Read at import of parameters.py (restart required to change).
SIMILARITY_MODE: str = os.environ.get("SIMILARITY_MODE", "gaussian")

POPULATION_CODING_ENABLED: bool = os.environ.get(
    "POPULATION_CODING_ENABLED", "1").strip().lower() not in ("0", "false", "no", "")

EDGE_POPULATION_CODING_ENABLED: bool = os.environ.get(
    "EDGE_POPULATION_CODING_ENABLED", "1").strip().lower() not in ("0", "false", "no", "")

# Sigma fallback for range-0 slots (e.g. BOUNDARY_ANCHORED slot 2).
SIGMA_FALLBACK_FOR_RANGE0: float = float(os.environ.get("SIGMA_FALLBACK_FOR_RANGE0", "5.0"))

HIGHER_LENS_ENABLED: bool = True

SPINE_IDENTITY_UNIFIED: bool = os.environ.get(
    "SPINE_IDENTITY_UNIFIED", "1") != "0"

JUNCTION_FAMILY_SPLIT: bool = os.environ.get(
    "JUNCTION_FAMILY_SPLIT", "1") != "0"

ORIENTATION_SPINE_WIRED: bool = os.environ.get(
    "ORIENTATION_SPINE_WIRED", "1") != "0"

ORIENTATION_SPINE_EXTRA: Tuple[Tuple[str, str], ...] = ()

ORIENTATION_PIXEL_ANCHORS: bool = os.environ.get(
    "ORIENTATION_PIXEL_ANCHORS", "1") != "0"

FE_SUBPIXEL_GABOR_ANCHOR: bool = os.environ.get(
    "FE_SUBPIXEL_GABOR_ANCHOR", "0") != "0"

FE_KEYPOINTS: bool = os.environ.get("FE_KEYPOINTS", "0") != "0"

FE_PLACE_LAYER: bool = os.environ.get("FE_PLACE_LAYER", "0") != "0"

# Lenses minted per PLACE.  Attribute lenses are deliberately NOT here: an
# attribute describes what a place is like, so folding its detections is right.
PLACE_LAYER_LENSES: Tuple[str, ...] = ("Orientation", "OrientationPol",
                                       "Texture", "Color",
                                       "Contour", "Boundary",
                                       "CornerPoint", "Blob", "BoundaryArc")

ORIENTATION_ANCHOR_WINDOW_FRAC: float = float(os.environ.get(
    "ORIENTATION_ANCHOR_WINDOW_FRAC", "0.625"))

ORIENTATION_ANCHOR_RF_FRAC: float = float(os.environ.get(
    "ORIENTATION_ANCHOR_RF_FRAC", "1.5"))

ORIENTATION_ANCHOR_FOLLOW_RF_RATIO: float = float(os.environ.get(
    "ORIENTATION_ANCHOR_FOLLOW_RF_RATIO", "0.5"))

CONTOUR_SPINE_MAP: bool = os.environ.get("CONTOUR_SPINE_MAP", "1") != "0"

KAPPA_SURROUND_SUPPRESS = 1.5

KAPPA_CONTOUR_CONTINUITY = 2.0

KAPPA_JUNCTION_CONTOUR = 2.5

# B.4 surround suppression similarity gate (dimensionless; not a radius).
THETA_SURROUND_SUPPRESS: float = 0.9

THETA_CONTOUR_EDGE: float = 0.15

# B.12 per-step pair caps that bound the O(n^2) emitter loops.
MAX_CONTOUR_PAIRS_PER_STEP: int = 2000

MAX_JUNCTION_CONTOUR_PAIRS: int = 2000


CONTOUR_N_SEQ: int = 20

CONTOUR_SEQ_LEVELS: int = 9                 # odd: zero sits on the centre level

CONTOUR_CORNER_TURN_FRAC: float = 0.25      # corner if |turn| > 0.25 * pi

CONTOUR_TOTAL_TURN_MAX: float = 8.0 * math.pi

CONTOUR_GEOM_BAND_BINS: int = 3             # corners within this many bins of 90 deg use geometry

BO_TEXTURE_BIN_MAX: float = 9.0

BO_RICHNESS_FALLBACK: float = 0.0

BO_CURVATURE_WEIGHT: float = 0.4

BO_TEXTURE_WEIGHT: float = 0.3

BO_COLOR_WEIGHT: float = 0.2

BO_GRAVITY_WEIGHT: float = 0.1

BO_CUE_SCALE: float = 2.0

BO_GRAVITY_SCALE: float = 10.0

BO_FRAGMENT_OWNERSHIP_ENABLED: bool = True

# Chain-wide consensus: the per-member estimate is blended along the contour
# (moving average) before it may switch side. A flip is allowed only at a
# corner (|signed turn| above BO_CORNER_FLIP_MIN_TURN) or a junction member;
# elsewhere a lone opposite member is absorbed into its neighbours.
BO_CONSENSUS_WINDOW_FRAC: float = 0.25

BO_CORNER_FLIP_MIN_TURN: float = 0.5

# Partner search (edge derivation). Radius is a multiple of the fragment's own
# flank offset (scale-relative); close same-chain neighbours inside
# BO_PARTNER_EXCLUDE_NEIGHBOURS are never partners, but a circle's far side
# (many members away) still pairs.
BO_PARTNER_RADIUS_SCALE: float = 2.0

BO_PARTNER_EXCLUDE_NEIGHBOURS: int = 2

BO_CALIBRATION_SLOPE: float = 1.0

BO_CALIBRATION_INTERCEPT: float = 0.0

# Enclosure (interior-field difference across the edge) is sampled at several
# scales, in multiples of INTERIOR_PROBE_PX. This replaces a separate
# surroundedness weight with a multi-scale enclosure term.
BO_SURROUND_PROBES: tuple = (1.0, 2.0, 4.0)

# Log-odds weights for the ownership vote. Derived by logistic fit on a
# synthetic ground-truth corpus (diagnostics/_round10_C_fit.py), never from a
# score. Contrast polarity is deliberately NOT a voter: V2 ownership is largely
# polarity-independent, so polarity stays a linking/descriptor property.
BO_LOGODDS_WEIGHTS: dict = {"convexity": 1.0, "enclosure": 1.2, "t_junction": 0.8}


# Color distance scale (RGB in [0, 1]³). Signal term exp(-d/σ_c).
SURFACE_GROUPING_SIGMA_C = 0.2

# Texture distance scale (2-dim quantized roughness/isotropy in [0, 1]²).
SURFACE_GROUPING_SIGMA_T = 0.3

# Absolute floor: candidate pairs below this raw signal are dropped
# before max-normalization.
SURFACE_GROUPING_MIN_SIGNAL = 0.05

# Spread gate: if max(signal) - min(signal) across candidates is below
# this, no edges are emitted (all-equal means nothing to discriminate).
SURFACE_GROUPING_SPREAD_MIN = 0.05

SURFACE_GROUPING_RADIUS_MULT = 1.5

SURFACE_GROUPING_MAX_NORMAL_DEG = 30.0

SURFACE_GROUPING_MAX_MATERIAL_DIFF = 0.30

CONTACT_R_MED_BOOTSTRAP = 1.0  # §1.12 CONTACT bootstrap default

TOPOLOGY_K_MAX = 4  # K_TOPOLOGY

DEGREE_KAPPA = 1.5

DEGREE_RADIUS_FLOOR = 1e-6


Q_T = 1.0  # Time quantization


THETA_CHANNEL_BASE_INIT = 0.15  # Lowered from 0.5. §2.7 thresholds must

DELTA_CHANNEL_HYST = 0.02

KAPPA_CHANNEL_THETA = 0.05

RHO_CHANNEL_TARGET = 0.2

ETA_CTX_CHANNEL = 0.05

ETA_FAT_CHANNEL = 0.05

BETA_F_CHANNEL = 0.95

KAPPA_C_CHANNEL = 0.05

KAPPA_R_CHANNEL = 0.05

THETA_CHANNEL_MIN = 0.05        # Lowered from 0.1. A silent channel's

THETA_CHANNEL_MAX = 0.9


# [U31 / S2b] The graded population DISTANCE (core/population_distance.py)
# as the edge-parameter metric, over the 8 U30 categories.  DARK: it changes
# every v2 edge score, so it is switchable now and measured before any default
# flip.  Legacy EdgeType classes never take this path.
MATCHER_USE_POPULATION_DISTANCE: bool = True

# Coverage/confidence factor: one measured axis must not read as four.
# final = raw_similarity * (floor + (1 - floor) * measured_weight_fraction)
MATCHER_POP_DIST_COVERAGE_FLOOR: float = 1.0  # 1.0 = absent axes neutral

# Aggregation over measured axes: "mean" (compensatory) or "min" (a single
# decisive-axis mismatch cannot be outvoted).
MATCHER_POP_DIST_AGG: str = "mean"

DENSE_NORMALISER: str = "local"

VIEWGRAPH_DROP_CLASSES: Tuple[str, ...] = ()


EDGE_UNPARAMETERISED_STRUCTURAL_MATCH: bool = True

EDGE_UNMEASURED_IS_NOT_EVIDENCE: bool = True


D_MAX = 10


GABOR_N_THETA = 12

GABOR_N_SF = 5

ORIENTATION_RICH_MARGINAL_BINS: int = 60

MAX_M_PREV_SIZE: int = 50_000

GABOR_SF_MIN = 0.06

GABOR_SF_MAX = 0.35

GABOR_SIGMA_X_FRAC = 0.56

GABOR_ASPECT = 0.5

GABOR_KERNEL_MAX = 113

GABOR_KERNEL_SIZE_FROM_MAX_SIGMA: bool = (
    os.environ.get("GABOR_KERNEL_SIZE_FROM_MAX_SIGMA", "1") == "1"
)

# Orientation axes use a deliberately narrower tuning curve than the generic
# DEFAULT_SIGMA_BINS=1.0 (adjacent-bin overlap 0.21 vs 0.61), so a one-bin
# orientation step is already ~1.8 sigma. Kept as the calibrated value.
POP_ORIENTATION_SIGMA_BINS: float = 0.566214533525346

# [B.1] SIFT-style histogram clamp threshold
B1_HIST_CLAMP = 0.2

# [B.1] Minimum phase resultant length for phase-difference computation.
# Below this, the phase is noise-dominated and differences are meaningless.
B1_PHASE_R_MIN = 0.1

GABOR_COMPLEX_POOL_RF_FRAC: float = 0.3

# SIGMA_THETA: NO orientation smoothing in the front-end (0.0 = off).
#   Cross-orientation competition is divisive (B1_NORM_*), not convolutional.
GABOR_COMPLEX_POOL_SIGMA_THETA: float = 0.0

# PHASE_ACROSS_SIGMA: phase pooling width ACROSS spatial positions (pixels),
#   used to build pool_phase for the phase-consistency block.
B1_PHASE_ACROSS_SIGMA: float = 2.0

# [AUDIT #1] Heeger semisaturation on gain-normalised energy (fixed ruler,
#   not a running max). B1_NORM_SIGMA_THETA: w(90 deg)=0.42.
B1_NORM_SIGMA: float = 0.05

B1_NORM_SIGMA_THETA: float = 1.2

FFT_KERNEL_THRESHOLD = 31


BINDER_COMPLETE_POSITION_MAP = True


GRAPH_CONTOUR_SUCCESSOR = True

CONTOUR_LANDMARK_KNN_K = 4

MATERIAL_CLIQUE_KNN_K: int = int(os.environ.get("MATERIAL_CLIQUE_KNN_K", "6"))

#: [M61 / STEP 4a] the MATERIAL DIVERGENCE FLOOR: a boundary between two regions that measure the
#: SAME material is not a boundary.  The emitter already computes the mean divergence
#: (`mat`, 0..1); this floor requires it to be at least this before an edge is emitted at all.
#: 0.0 is OFF (every pair survives), so the flag ships inert.
MATERIAL_DIVERGENCE_FLOOR: float = float(os.environ.get("MATERIAL_DIVERGENCE_FLOOR", "0.0"))


FIELD_THREADS = 4

PYRAMID_N_LEVELS = 4

MIN_PYRAMID_DIM = 16

DIVISIVE_SIGMA = 0.1

DIVISIVE_POOL_RADIUS = 2.0

DIVISIVE_POOL_SIGMA = 2.0

DIVISIVE_W_SPATIAL = 0.7

DIVISIVE_W_CROSS = 0.3

# [B2b — AUDIT #2] Orientation pooling width for the lens across-anchor pool.
# Formula: w_theta = exp(-0.5*(d_theta / σ)²)  (standard Gaussian).
# With σ = 1.2: w(90°) = exp(-0.5*((π/2)/1.2)²) ≈ 0.424 — inside the
#   0.3–0.6 biological band.
DIVISIVE_SIGMA_THETA = 1.2          # orientation pooling width, radians

FIELD_DIVISIVE_THETA_SELECTIVE: bool = True

DIVISIVE_SIGMA_SF = 0.8             # log2 spatial-frequency width

DIVISIVE_ANISO_POOL_RADIUS = 16.0   # px; NOT DIVISIVE_POOL_RADIUS

COLOR_CONTRAST_RADIUS = 3

ILLUMINANT_TOP_FRAC = 0.1

#: [M53 / C2, D7; M54 / CLOSE-3] Attach already-computed opponent retinex channels on the rich=False
#: path so Color nodes carry real opponent populations instead of raw-RGB COLOR_LEGACY. Shipped ON.
OBSERVATION_RETINEX_ON_SPARSE = True

#: [M53 / C3, D9; M54 / CLOSE-3] Orientation-divergence texture barrier in perception.interior_field
#: so texture-defined boundaries at equal mean luminance and colour still enclose. Shipped ON.
INTERIOR_TEXTURE_BARRIER = True

#: [M54 / CLOSE-4, C1, D8] Run the oriented quadrature bank on opponent chroma planes (rg, by)
#: alongside luminance and combine energy via elementwise max so isoluminant colour boundaries
#: produce oriented responses, contours (PEAK_CHAIN), and dense nodes. Shipped ON.
CHROMATIC_ORIENTED_BANK = True


TEXTURE_BOUNDARY_GABOR: bool = True


ORIENTATION_N_CONTRAST = 16

ORIENTATION_MIN_RESPONSE = 0.02

SIMPLE_CELL_GAIN = 0.8

SIMPLE_PHASE_SNR_MIN = 0.4

SIMPLE_SNR_FLOOR = 0.1

# [B.30 Tier-1 Fix A / B.15] |normalized signed phase-0 response|
# above this classifies the anchor as ON- or OFF-dominant; below, as
# balanced. Consumed by polarity_lens.PolarityLens._anchor_polarity.
POLARITY_ON_THRESHOLD = 0.35


# [B.46] Retinal ON/OFF front end (draft: retinal_frontend.py).
# Difference-of-Gaussians center/surround, then half-wave rectified
# into the ON and OFF channels the Gabor bank runs on separately.
RETINAL_CENTER_SIGMA = 1.0

RETINAL_SURROUND_MULT = 3.0


TEXTURE_MIN_WINDOW = 8

CONTENT_WINDOW_ENERGY_FRAC: float = 0.5

CONTENT_WINDOW_MAX_PX: float = 48.0

CONTENT_CELL_ENERGY_FRAC: float = 0.30

#: [M57 / 3.10] The dense tier's measurement floor on the field's normalised energy.  A cell
#: whose peak is below this carries no measurable modulation of the adapted luminance, so it
#: emits NO node.  (Units: the normalised V1 complex energy; a real material reads 0.1-30, the
#: bank's own float noise on a constant frame reads ~1e-6.)
CONTENT_CELL_ENERGY_FLOOR: float = 0.01

#: [M57 / 3.10] Keypoint nodes are thinned to the MATERIAL scale: the strongest point within this
#: many front-end pixels wins.  The detector's own 2 px NMS is right for corners and wrong for a
#: texture sample (a dozen corner points down one edge are one material).
CONTENT_KEYPOINT_SEP_PX: float = 8.0

CONTENT_NODE_MAX_PER_KIND: int = 120


AF_MAX_DELTA_THETA = math.pi / GABOR_N_THETA

AF_PERP_FRAC = 0.3

AF_LONGITUDINAL_MULT = 3.0

AF_SIGMA_THETA = 0.15

AF_GAIN = 1.0

CONTOUR_PEAK_STRENGTH_CLIP = 29.84

CONTOUR_PEAK_COHERENCE_CLIP = 0.4925

BO_SIGNED_EDGE_ENABLED: bool = True

INTERIOR_EDGE_PENALTY: float = 6.0

INTERIOR_ENCLOSURE_SCALE: float = 3.0

INTERIOR_WORK_SIZE: int = 64

INTERIOR_PROBE_PX: float = 3.0

INTERIOR_FIELD_CACHE_SIZE: int = 8

INTERIOR_EDGE_FLOOR_PCT: float = 95.0

INTERIOR_EDGE_NOISE_K: float = 2.0

INTERIOR_EDGE_SCALE_PCT: float = 90.0


COCIRCULAR_MAX_PATH_ANGLE: float = math.pi / 6.0

# [STAGE 7 / PHASE 7] `lenses/v2.py` reads JUNCTION_ARM_CLUSTER_TOL with a
# fallback of pi/36 and NO declaration anywhere: the knob existed only in the
# call site.  Declared at the value the fallback already supplied.
JUNCTION_ARM_CLUSTER_TOL: float = math.pi / 36.0

SETTLE_MAX_ITERS = 6

SETTLE_STABILITY_EPS = 0.02


SPATIAL_CELL_MIN = 4.0

EDGE_MIX_GAMMA: float = 0.98            # Per-step temporal mass decay (half-life ~34 steps)

EDGE_MIX_MERGE_TOL: float = 1.0         # Bin tolerance for prototype clustering (L-infinity)

EDGE_MIX_MAX_MODES: int = 4             # Maximum joint modes per edge mixture

# Adaptation scale as a fraction of the short image side. SCENE-SCALE ON
# PURPOSE: an object must not be its own illuminant estimate. This is the same
# lesson as the B8 Retinex fix ([AUDIT #14]) -- tying the scale to
# extraction_scale made large regions divide by themselves.
LUM_ADAPT_FRAC: float = 0.15

# Semisaturation = L0 + A * local_mean. A=1 maps local-mean luminance to 0.5.
LUM_ADAPT_A: float = 1.0

# Absolute floor so TRUE BLACK STAYS BLACK (without it, 0 maps to 0/TINY=0
# anyway, but the floor is what bounds the response slope near zero).
LUM_ADAPT_L0: float = 0.02

LENS_POOL_NORMALIZE: bool = True

LENS_POOL_PRIOR_MASS: float = 1.0

B2_COS_SIGMA_SF: float = 0.8

# [B18] Noise floor, expressed as a fraction of gain-normalised energy. Below
# this the filter is responding to numerical noise, not structure. MUST be
# re-measured after B19 lands: adaptation halves the mean energy, so a floor
# calibrated on raw luminance silently discards real signal.
B18_NOISE_FLOOR: float = 0.01

B18_SIGMA0: float = 0.02         # semisaturation floor

B18_W_CENTER: float = 1.0        # weight of the (theta, sf) cross-channel pool

B18_W_SURROUND: float = 1.0      # weight of the spatial surround

# Surround sigma = RATIO x typical RF sigma, derived from the bank rather than
# hard-coded, so it tracks multi-scale banks automatically.
B18_SURROUND_RATIO: float = 3.0

ENDSTOP_FLANK_KAPPA: float = 1.5

ENDSTOP_ENERGY_FRAC: float = 0.25

ENDSTOP_DOUBLE_RATIO: float = 0.6

ENDSTOP_EPS: float = 1e-6

ENDSTOP_NMS_MULT: float = 2.0

ENDSTOP_RIM_FRAC: float = 1.0

ORIENTATION_PHASE_BINS: int = 24

ORIENTATION_CONTRAST_BINS: int = 8

ORIENTATION_C50: float = 0.5


JUNCTION_COLLINEAR_TOL: float = math.pi / 6.0  # radians (30 deg) for T/X collinearity

JUNCTION_STAR_TOL: float = math.pi / 12.0      # radians (15 deg) base tolerance for Star uniformity

JUNCTION_SATURATION_ARMS: int = 4              # Arm count where z saturates to 1.0

KAPPA_JUNCTION_RADIUS: float = 2.0

COLOR_LUM_BINS: int = 8

COLOR_RG_BINS: int = 16

COLOR_BY_BINS: int = 12

COLOR_SAT_BINS: int = 8

COLOR_HUE_BINS: int = 16  # Circular -> range 8.0

COLOR_RETINEX_SIGMA_FINE_RATIO: float = 1.0   # L/M channels (fine detail)

COLOR_RETINEX_SIGMA_COARSE_RATIO: float = 4.0 # S channels (coarse detail)

COLOR_LOG_OPPONENT_ALPHA_LM: float = 1.5

COLOR_LOG_OPPONENT_ALPHA_S: float = 2.5 * 1.8  # = 4.5

COLOR_BY_WEIGHT: float = 1.8

COLOR_SAT_SCALE: float = 3.0

COLOR_ILLUM_FRAC: float = 0.25

COLOR_ACHROMATIC_EPS: float = 0.02

CURVE_COMPLEX_PARALLEL_TOL_RAD: float = math.pi / 12.0

CURVE_COMPLEX_TEMPLATE_BINS: int = 8

REGION_SHAPE_CURV_BINS: int = 16

REGION_SHAPE_HIST_LEVELS: int = 8

REGION_SHAPE_AREA_BINS: int = 8

REGION_SHAPE_ASPECT_BINS: int = 8

SYM_RESAMPLE_N: int = 48

SYM_N_AXES: int = 12

SYM_TAU: float = 0.20

SYM_FOLD_THRESHOLD: float = 0.80

SYM_ISOTROPIC_SPREAD: float = 0.05

SYM_AXIS_UNDEFINED_BIN: int = 12

KAPPA_ILLUSORY_MAX_GAP: float = 6.0

ILLUSORY_ANGLE_TOL_RAD: float = math.pi / 12.0

ILLUSORY_MAX_CANDIDATES: int = 1000

# Cross-type polymorphic family projection penalty (10% discount)
EDGE_CROSS_FAMILY_PRIOR: float = float(
    os.environ.get("EDGE_CROSS_FAMILY_PRIOR", "0.90")
)

FRONT_END_REF_DIAGONAL_PX: float = 362.0386719678744  # sqrt(256^2 + 256^2)

CONTOUR_SIGMA_THETA: float = 0.45

CONTOUR_SIGMA_DIST: float = 3.5

CONTOUR_COS_POWER: float = 2.0

CONTOUR_STRENGTH_THRESHOLD: float = 0.12

CONTOUR_MIN_LENGTH: int = 12

CONTOUR_MAX_TRACING_STEPS: int = 350

CONTOUR_MAX_SEEDS: int = 180

CONTOUR_INTERIOR_PERCENTILE: float = 99.5

CONTOUR_MIN_ABS_STRENGTH: float = 1e-3

# [Phase 2 / contour field] V1/V2/V4 field parameters.
# Declared here so they are auditable and tunable rather than buried as
# getattr defaults inside perception/contour_field.py.
PEAK_RIDGE_SPACING_FRAC: float = 1.0

# Relative peak gate (fraction of the summed-integration maximum).
PEAK_MIN_INTEGRATION_FRAC: float = 0.15

PEAK_MIN_INTEGRATION_ABS: float = 0.048

COCIRCULAR_WIDE_SIGMA_FRAC: float = 2.0

COCIRCULAR_WEIGHT: float = 0.25

ENDSTOP_MAX_RADIUS_FRAC: float = 2.0

# k for the endstopped-MAP floor: a sample is evidence only if the channel's
# own map slice clears max(med + k*MAD, EPS_Q).
ENDSTOP_ENERGY_K: float = 3.0

ENDSTOP_EPS_Q: float = 0.00595069462503979

CURVATURE_MAX_RADIUS_FRAC: float = 2.0

PEAK_ANCHOR_BASE: int = 1_000_000_000

# Chain anchors are offset from the peak base by this much so that a chain
# ordinal can never collide with a peak index (peak indices are bounded by
# the frame's peak count, far below this).
CHAIN_ANCHOR_OFFSET: int = 100_000

# [Phase 1 / singular points] Corner anchors form a third disjoint band above
# the peak and chain bands so a corner ordinal cannot collide with either.
CORNER_ANCHOR_OFFSET: int = 200_000

# Minimum boundary turn for a chain vertex to be a corner rather than smooth
# curvature (radians). ~34 deg: a structural sharp/smooth separation, not a
# tuned detection threshold -- a right-angle corner is pi/2 (~1.57), a gentle
# bend is well under this.
CORNER_MIN_TURN: float = 0.60


#: [L4] Corner turn threshold (degrees) for a CONTOUR_PEAK to count as a
#: vertex: the chain tangent must turn this far against a chain-neighbour.
#: Pre-registered from the tracer calibration (consecutive-peak angle q0.90).

FE_SUBPIXEL_PEAK_POS: bool = False

#: [L4] Corner de-duplication radius (px): two detected corners closer than
#: this are one vertex (a box corner often carries two nearby turning peaks).


#: [1a] Soft binder channel gate: replace the norm_sig >= threshold pass/fail
#: with a weight in [0,1] rising smoothly across a band around the threshold.
#: [FINAL CHECK G] turned ON by default: B (edge stability) passes (both
#: families KEPT, preservation ~0.88, beats_null).
FE_SOFT_CHANNEL_GATE: bool = True


#: [1c] Signal percentile used to normalize candidate signals (instead of the
#: maximum).  Derived on DEV from signal stability; q0.95 by the stated rule.
FE_SOFT_GATE_PERCENTILE: float = 0.95

#: [1c] Band half-width around the threshold (in normalized-signal units).
#: Derived on DEV as the typical change in a counterpart candidate's measured
#: value between a scene and its +2px shift.
FE_SOFT_GATE_BAND: float = 0.10

#: [1c] Absolute noise floor added to every graded weight.  Derived on DEV
#: from blank/null-frame candidate values.
FE_SOFT_GATE_NOISE_FLOOR: float = 0.05

#: [1a] When True, the graded weight also becomes the edge's signal weight
#: (not only the EdgeParams.confidence slot), so weight-aware downstream
#: paths see it.  Old graphs without weights use the stated default (1.0).
FE_SOFT_GATE_EDGE_WEIGHT: bool = True

FE_SOFT_GATE_CENTRE_SHIFT: float = 0.0


#: [2] Dimension of each symbol's fixed random vector.

#: [2] Fixed self_weight on a node's own address term (stops a weak edge from
#: being normalized up to full strength).

#: [2] Number of WL levels kept (1..3), mirroring the existing L6 flag.


GREY_FORM: str = os.environ.get("GREY_FORM", "linear")

KP_GRADED_SIMILARITY: bool = os.environ.get(
    "KP_GRADED_SIMILARITY", "0") != "0"

KP_GRADED_VARIANT: str = os.environ.get("KP_GRADED_VARIANT", "wide")

#: [M16] The POPULATION arm's tuning (core/keypoint_classes.POPULATION_SPECS).
#: Measured on FIT, same cells: theta-sigma 1 bin with weights (8,1,1) 0.942;
#: (4,1,2) 0.956; theta-sigma 2 bins (8,1,1) 0.952; **theta-sigma 2 bins (4,1,2)
#: 0.959** -> "theta2-balanced".  This is the arm the mission ships.
KP_GRADED_POP_VARIANT: str = os.environ.get(
    "KP_GRADED_POP_VARIANT", "theta2-balanced")

KP_GRADED_POPULATION: bool = os.environ.get(
    "KP_GRADED_POPULATION", "0") != "0"


KP_POPULATION_PAYLOAD_STRICT: bool = os.environ.get(
    "KP_POPULATION_PAYLOAD_STRICT", "0") != "0"

BOUNDARY_CIRCULARITY_RADIAL: bool = os.environ.get(
    "BOUNDARY_CIRCULARITY_RADIAL", "1") != "0"


KP_ANISOTROPY_RATIO: bool = os.environ.get("KP_ANISOTROPY_RATIO", "1") != "0"

KP_NOISE_FLOOR_K: float = float(os.environ.get("KP_NOISE_FLOOR_K", "6.0"))

INTERIOR_EDGE_ABS_MIN: float = float(os.environ.get("INTERIOR_EDGE_ABS_MIN", "%.10f" % (0.5 / 255.0)))

INTERIOR_CHROMA_BARRIER: bool = os.environ.get("INTERIOR_CHROMA_BARRIER", "1") != "0"

LENS_AREA_FROM_SHAPE: bool = os.environ.get("LENS_AREA_FROM_SHAPE", "1") != "0"

LENS_ANCHOR_RESOLUTION: bool = os.environ.get("LENS_ANCHOR_RESOLUTION", "1") != "0"

```

### `graph/cache.py:17-17` — const `ROOT`

```python
ROOT = Path(__file__).resolve().parents[1]
```

### `graph/cache.py:23-28` — def `frontend_source_digest`

```python
def frontend_source_digest(root: Path = ROOT) -> str:
    """Identify the entire graph writer, independent of matcher source."""
    sources = list(_SOURCE_FILES)
    for folder in _SOURCE_DIRS:
        sources.extend(p.relative_to(root).as_posix() for p in (root / folder).glob("*.py"))
    return source_digest(root, sources)
```

### `graph/recipe.py:30-33` — def `ensure_recipe`

```python
def ensure_recipe() -> None:
    """Initialize once; do not overwrite a harness's subsequent overrides."""
    if not _RECIPE_COOKED:
        apply_recipe()
```

### `matching/m70/__init__.py:3-3` — const `CHANNELS`

```python
CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
```

### caller `p6ext/runner.py:1-17` (references `Evidence`)

```python
"""Build Q Stage 1: opt-in sequential runner wiring p6ext to the live
M70 contracts (L0 ego guard, L1 tracked-frame placemap, L2 Phase A/B
tracking, L4<->L5 glue via adapters + KeyframeController + Evidence).

OPT-IN ONLY: nothing in live code imports this module and every live
default is unchanged.  Stage 2 (``p6ext.rigidity``) is wired behind
``enable_stage2``; Stage 3 (``p6ext.partgraph``) behind
``enable_stage3`` [Build S] with scores kept in a separate
``partgraph_*`` namespace (never stacked into L5 evidence).
``p6ext.stage0b`` remains unwired.
"""
from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
```

### caller `p6ext/runner.py:21-49` (references `Evidence`)

```python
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
from .ego_cohort import (_ego_similarity_2d, _epoch_order,  # noqa: F401
                       _founding_cohort)  # noqa: F401
```

### caller `p6ext/runner.py:83-111` (references `Place`)

```python
            pairs = [(by[k], tuple(map(float, v)))
                     for k, v in corr.items() if k in by]
        if not pairs:
            return by, np.zeros((0, 3)), np.zeros((0, 2))
        return (by, np.array([a for a, _b in pairs], float),
                np.array([b for _a, b in pairs], float))
    except Exception:
        return None, None, None


# --------------------------------------------------------------- track map
class TrackIDMap:
    """Persistent ``track_id <-> place_id`` for one sequence.

    Live `Place.place_id` is re-minted per rebuild
    (`placemap.py:1221`), so cross-frame identity lives HERE, assigned
    by correspondence propagation (`inherit`), never on the frozen
    PlaceMap.  Place ids embed their view_id, so they are unique
    across frames of one runner; a place with no predecessor mints a
    fresh track id, and a track whose place vanishes simply stops
    being observed (the controller's Lifecycle ages it out).
    """

    def __init__(self) -> None:
        self._by_pid: Dict[str, str] = {}
        self._by_track: Dict[str, str] = {}
        self._n = 0

    def _mint(self) -> str:
```

### caller `scripts/inspect_channels.py:32-60` (references `READOUT_DIMS`)

```python
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from PIL import Image

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
CH_ATTR = {"BOUNDARY": "boundary", "COLOUR": "colour",
           "SURFACE": "surface", "STRUCTURE": "structure"}
from matching.m70 import contracts as _CT  # [Step 1D] single source
DIMS = {ch: int(_CT.READOUT_DIMS[ch]) for ch in CHANNELS}
TARGETS = {"cat1": [15, 19, 22, 26, 38, 54, 81],
           "cat5": [51, 238, 239], "cat3": [25, 100, 200],
           "white": [10, 30, 50]}
#: [Phase D] clip file per tag (white's file is a content hash).
CLIP_FILES = {"white": "zds_32c2f85789855cc883a8483279c75f99.mp4"}
EDGE_COLORS = {
    "contour_collinear": "#2ca02c", "contour_cocircular": "#17becf",
    "corner_turn": "#d62728", "parallel_edge": "#9467bd",
    "termination": "#e377c2", "amodal_link": "#7f7f7f",
    "border_ownership": "#ff7f0e", "junction_link": "#8c564b",
    "colour_smooth": "#7fb069", "colour_continues": "#4d908e",
    "contrast_step": "#d62728",
    "texture_consistent": "#2ca02c", "shading_continuity": "#1f77b4",
    "fold_step": "#e377c2", "texture_boundary": "#ff7f0e",
```

### caller `scripts/inspect_channels.py:147-175` (references `Evidence`)

```python
        if g is None:
            continue
        counts[ch] = dict(Counter(e.kind for e in g.edges))
        lst = []
        for e in g.edges:
            if e.a in idx_of and e.b in idx_of:
                lst.append((idx_of[e.a], idx_of[e.b], e.kind, float(e.weight)))
        out[ch] = lst
    return out, counts


def run_capture(tag, frames, targets, tmp_root, z5=False):
    """Z4 closed-loop run; lightweight capture every frame, rich at targets."""
    import pc_eval_video as PEV
    from p6ext.accumulate import Evidence
    from p6ext.runner import Stage1Runner
    _enr = {}
    if z5:
        _enr = dict(coverage_fill=True)  # [Part 4] typed/additive/colour sole path
    stored, view0 = PEV.enroll(frames, tag, tmp_root, **_enr)
    _z5kw = {}  # [Part 4] Z5 sole path
    r = Stage1Runner(
        [stored], llr_profile=PEV.harness_profile(),
        enable_ego_gate=True, enable_rigidity_2d=True,
        allow_ordinal_depth_edges=True, enable_top_down_feedback=True, **_z5kw)
    r.controller.ports.accumulate_2d = Evidence(r._score)
    tr = PEV.LKTracks()
    tr.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    tmax = min(max(targets) + 1, len(frames) - 1)
```

### caller `scripts/inspect_channels.py:704-732` (references `READOUT_DIMS_V1`)

```python


def _kind_counts_text(counts, ch):
    lines = [f"{ch} edges total={sum(counts.get(ch, {}).values())}"]
    for k in CHANNEL_KINDS[ch]:
        lines.append(f"  {k}: {counts.get(ch, {}).get(k, 0)}")
    return "\n".join(lines)


def panel_boundary(pm_z4, edges, counts, bbox, tag, t, outdir):
    img = pm_z4["image"]
    anch, B = pm_z4["anchors"], pm_z4["mats"]["BOUNDARY"]
    r = pm_z4["support"]
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=170)
    fig.suptitle(f"{tag} t={t}: BOUNDARY (58 = v1: [0:24] 3 rings x 8 sector grad densities + [24:31] corner/junction/border_own/curvature/t_junc/vertex/termination + [31:39] axial hist8 + [39:58] extended chroma/curvature-moments/entropy — READOUT_DIMS_V1) — {_tracked_mode()}",
                 fontsize=14)
    ax = axes[0, 0]
    _base(ax, img, "oriented sticks (ring1 inner / ring2 outer) + edge flags")
    fa = pm_z4["frame_angle"]
    for ring, (cols, rad0) in enumerate((((0, 8), 0.35 * r), ((8, 16), 0.62 * r))):
        sub = B[:, cols[0]:cols[1]]
        scale = np.percentile(sub, 95) if sub.size else 1.0
        scale = scale if scale > 0 else 1.0
        for i in range(len(anch)):
            for k in range(8):
                v = sub[i, k] / scale
                if v <= 0.02:
                    continue
                ang = fa[i] + k * math.pi / 8
```

### caller `scripts/make_xray_z8b.py:292-320` (references `Place`)

```python
            'frames_with_par_report': sum(1 for t in range(lo,hi+1) if 'par_hard_px' in (figs.get(t,{}).get('seed_info') or {}))}}
    print(f'  clip {tag} t{lo}-{hi}: popped {pop}/{hi-lo+1} {dict(src_c)}')
    return stats

def render_parallax_strip():
    """[Build Z8a.1 #1] synthetic parallax honesty strip:
    (a) lateral two-plane pan + VERIFIED EgoObs -> parallel flow
    ABSTAINS yaw_translation_ambiguity, 0 edges (the Z8a shortcut
    is closed: ego fit alone cannot witness no-rotation);
    (b) same flow + independent gyro witness -> observable,
    near>far sign-correct (raster shown);
    (c) convergent radial two-plane flow -> observable sign-
    correct WITHOUT any gyro witness (FOE branch);
    (d) pure yaw -> ego PLANAR_2D, dorsal abstains (0 false edges)."""
    from matching.m70.contracts import Place, PlaceMap, PlaceReadouts
    from matching.m70.dorsal import MotionField, Flow, GlobalMotion, motion_parallax_order, tracked
    from p6ext.ego import EgoRegime, classify_ego_regime
    from p6ext.figure import build_figure, rasterize_depth_order, seeds_from_points
    rng = np.random.default_rng(7)
    near = np.c_[rng.uniform(30, 610, 30), rng.uniform(30, 450, 30)]
    far = np.c_[rng.uniform(30, 610, 30), rng.uniform(30, 450, 30)]
    prev = np.vstack([near, far]); cur = prev.copy()
    cur[:30] += [12., 0.]; cur[30:] += [4., 0.]
    cur += rng.normal(0, 0.08, cur.shape)
    obs = classify_ego_regime(prev, cur, np.ones(len(prev), bool), (640, 480), noise_px=0.35)
    ids = [f"p{i}" for i in range(60)]
    places = tuple(Place(i, "v", "o", "sample", tuple(map(float, a)), (320., 240.), 200., 0., 0., 0., 0., 3, 8) for i, a in zip(ids, prev))
    ro = tuple(PlaceReadouts(i, (0.,)*17, (0.,)*8, (0.,)*10, (0.,)*24) for i in ids)
    pm = PlaceMap("v", "o", (320., 240.), 200., 30., places, ro)
```

### caller `scripts/make_xray_z8b.py:336-364` (references `PlaceMap`)

```python
    cur_r = prev.copy()
    cur_r[:30] = cen + 1.05 * (prev[:30] - cen)
    cur_r[30:] = cen + 1.015 * (prev[30:] - cen)
    cur_r += rng.normal(0, 0.08, cur_r.shape)
    field_r = tracked(pm, {ids[i]: tuple(cur_r[i]-prev[i]) for i in range(60)})
    cue_rad = motion_parallax_order(pm, field_r, GlobalMotion((320., 240.)), obs, fg_weights=fw0)
    ok_r, tot_r = _sign(cue_rad)
    dord_r = rasterize_depth_order(cue_rad, pm.places, (480, 640), support_radius=30.) if cue_rad.observable else None
    # (d) pure yaw
    th = 0.02; Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    prev_y = prev[:40].copy()
    cur_y = (prev_y-cen)@Rm.T + cen + np.array([2., 0.]) + rng.normal(0, 0.08, prev_y.shape)
    obs_y = classify_ego_regime(prev_y, cur_y, np.ones(40, bool), (640, 480), noise_px=0.35)
    ids_y = [f"p{i}" for i in range(40)]
    pm_y = PlaceMap("v", "o", (320., 240.), 200., 30., places[:40], ro[:40])
    field_y = tracked(pm_y, {ids_y[i]: tuple(cur_y[i]-prev_y[i]) for i in range(40)})
    cue_y = motion_parallax_order(pm_y, field_y, GlobalMotion((320., 240.)), obs_y, fg_weights={p: 0.0 for p in ids_y})
    fig, axs = plt.subplots(1, 4, figsize=(19, 5))
    axs[0].set_facecolor("black")
    for i, a in enumerate(prev):
        c = "red" if i < 30 else "cyan"
        axs[0].plot(a[0], a[1], "o", color=c, ms=4)
        axs[0].arrow(a[0], a[1], (cur[i,0]-prev[i,0])/3, 0, color=c, head_width=3)
    axs[0].set_xlim(0, 640); axs[0].set_ylim(480, 0); axs[0].axis("off")
    axs[0].set_title(f"(a) lateral pan flow\nverified EgoObs: {cue_verified.abstain_reason} edges={len(cue_verified.ordinal_edges)}\nbare label: {cue_bare.abstain_reason}", fontsize=9)
    axs[1].imshow(dord, cmap="RdBu_r", vmin=-1, vmax=1) if dord is not None else axs[1].imshow(np.zeros((480,640)))
    axs[1].axis("off"); axs[1].set_title(f"(b) + gyro witness: observable={cue_gyro.observable}\nedges={len(cue_gyro.ordinal_edges)} sign={ok_g}/{tot_g}", fontsize=9)
    axs[2].imshow(dord_r, cmap="RdBu_r", vmin=-1, vmax=1) if dord_r is not None else axs[2].imshow(np.zeros((480,640)))
    axs[2].axis("off"); axs[2].set_title(f"(c) convergent radial, no gyro: {cue_rad.abstain_reason}\nobs={cue_rad.observable} edges={len(cue_rad.ordinal_edges)} sign={ok_r}/{tot_r}", fontsize=9)
```

### caller `graph/build.py:14-42` (references `Subgraph`)

```python
anchors, positions and signatures are unchanged) and simply never builds
edges.  ``subgraph.edges`` / ``edge_params`` / ``weights`` come back empty.
"""
from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from core.graph_types import Subgraph


@dataclass
class ImageGraph:
    """One image's graph, in the exact types the matcher consumes."""

    name: str
    #: the pipeline's situation window (core.graph_types.Subgraph)
    subgraph: Subgraph
    #: node id -> (lens_type, TypedSignature)   (the SignatureProvider view)
    sigs: Dict[int, Tuple[str, Any]]
    #: node id -> observation anchor it was first bound from
    node_anchor: Dict[int, Any]
    #: [v2.2] node id -> (x, y) position recorded for EVERY graph node
```

### caller `graph/build.py:102-130` (references `ConceptGraph`)

```python
            out.append((subtype, x, y, conf))
    out.sort(key=lambda r: (round(r[2], 6), round(r[1], 6),
                            r[0], -round(r[3], 9)))
    return out


def _remember_position(cg: Any, nid: int, det: Any,
                       positions: Optional[Dict[Any, Tuple[float, ...]]]) -> None:
    """Record ``det``'s (x, y) on node ``nid`` -- the old binder's gate, kept.

    A detection that measured its own place (``_place_pos``) wins.  Otherwise
    the step position map is consulted ONLY for place lenses while the place
    layer is on, so a folded attribute node (one signature class standing for
    dozens of locations) is never pinned to whichever anchor sorted first.
    First write wins downstream (ConceptGraph), exactly as before.
    """
    p = getattr(det, "_place_pos", None)
    if p is None:
        if positions is None:
            return
        from core.place_key import is_place_lens, place_layer_on
        k = str(getattr(det, "k", "") or "")
        if k and not (place_layer_on() and is_place_lens(k)):
            return
        p = positions.get(getattr(det, "alpha", None))
    if p is not None:
        cg.note_pattern_node_position(nid, p)


```

### caller `graph/build.py:141-169` (references `ConceptGraph`)

```python
    written, kept so the multi-step contract is unchanged).  The graph read
    out is the LAST presentation's window, exactly as the single-step route
    reads its one step.  ``n_steps = 1`` is the single-step route, unchanged.

    ``trace``: a dict the caller owns; filled with the last step's working
    objects (observation, concept graph, detections, the position maps, node
    ids).  Diagnostics only.  (The pre-Build-G ``binder`` / ``channels_by_step``
    trace keys are gone with the binder.)

    ``record_co_located`` is accepted for backward compatibility and ignored:
    the CO_LOCATED edge writer it instrumented was deleted with the binder;
    ``co_located_raw`` is no longer produced.
    """
    import parameters as P
    from concept_graph import ConceptGraph
    from core.hashing import _detection_sort_key
    from core.place_key import sig_hash_of
    from dynamics.settle import SettleLoop
    from graph.higher import HigherLensTier, _HIGHER_LENS_OUTPUT_SORTED
    from graph.observation import (
        derive_anchor_positions, derive_extraction_scale, make_signature_provider,
        observed_subgraph, surround_suppress,
    )
    from lenses.derived_common import (LENS_DECLARATION_BY_NAME,
                                       declared_lens_order, junction_alias,
                                       missing_inputs_runs_empty)
    from perception.observation_2d import Observation2D

    t_start = time.time()
```

### caller `graph/cache.py:1-27` (references `settings_digest`)

```python
"""Local graph cache keyed by image content, settings, and writer sources."""
from __future__ import annotations

import hashlib
import os
import pickle
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from core.digests import settings_digest, source_digest
from graph.build import ImageGraph, build_graph
from graph.recipe import ensure_recipe

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = Path(os.environ.get("PERCEPT_GRAPH_CACHE", ROOT / ".cache" / "graphcache"))
_SOURCE_DIRS = ("core", "perception", "lenses", "graph", "dynamics", "parameters")
_SOURCE_FILES = ("concept_graph.py",)


def frontend_source_digest(root: Path = ROOT) -> str:
    """Identify the entire graph writer, independent of matcher source."""
    sources = list(_SOURCE_FILES)
    for folder in _SOURCE_DIRS:
        sources.extend(p.relative_to(root).as_posix() for p in (root / folder).glob("*.py"))
```

### caller `graph/cache.py:29-57` (references `settings_digest`)

```python


@lru_cache(maxsize=1)
def _loaded_source_digest() -> str:
    # Runtime code was loaded from this checkout. A new process reads new code.
    return frontend_source_digest()


def key_for(image: np.ndarray) -> str:
    image = np.ascontiguousarray(image)
    ensure_recipe()
    h = hashlib.sha256()
    h.update(repr((image.dtype.str, image.shape)).encode())
    h.update(_loaded_source_digest().encode())
    h.update(settings_digest().encode())
    h.update(image.tobytes())
    return h.hexdigest()


@lru_cache(maxsize=4)
def _read_or_build(cache_dir: Path, key: str, shape: tuple[int, ...],
                   dtype: str, pixels: bytes) -> ImageGraph:
    path = cache_dir / f"{key}.pkl"
    try:
        with path.open("rb") as fh:
            graph = pickle.load(fh)  # Local cache only; do not import external pickles.
        if isinstance(graph, ImageGraph):
            return graph
    except (FileNotFoundError, EOFError, pickle.UnpicklingError, ImportError, AttributeError):
```

### caller `graph/higher.py:1-20` (references `Detection`)

```python
"""Dispatch for the declared higher perceptual lens tier."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from core.types import Detection
from graph.observation import make_signature_provider
from lenses.derived_common import LENS_DECLARATION_BY_NAME
from lenses.v2 import BorderOwnershipLens, ContourLens, JunctionLens, TextureBoundaryLens
from lenses.v4 import CurveComplexLens, IllusoryContourLens, RegionShapeLens, SurfaceLens
from lenses.derived_base import EndStoppedLens


# [P0-1] HOW EACH LENS'S OUTPUT ENTERS THE SHARED DETECTION DICT.
#
# The canonical order every reader of the dict sees is the detection sort
# key. The V1/V2 lenses' outputs are sorted before they enter the dict; the
# ONE-ROUTE group (EndStopped, RegionShape, Polarity, TextureBoundary)
# enters in the lens's own order, which is what it always did. The
# declaration table says what each lens READS; this table says how its
```

### caller `graph/higher.py:35-63` (references `Detection`)

```python
    "CurveComplex": False,
}


class HigherLensRunner:
    """Shared dispatch for the episode pipeline and the single-view builder."""

    def _run_higher_lens(
        self,
        name: str,
        t: int,
        cg: Any,
        sig_provider: Any,
        anchor_positions: Dict[Any, Tuple[float, ...]],
        current_detections_by_k: Dict[str, List[Detection]],
        extraction_scale: float,
        observation: Any,
    ) -> List[Detection]:
        """Run ONE higher lens with the arguments it has always been given.

        The dispatch is per lens because the CALLS differ (some lenses take
        the whole detection dict, some a named subset; some read the
        observation, some do not; the V1/V2 lenses take the providers'
        signature provider and the field lenses the floor's). The ORDER of
        the calls is NOT decided here: it is derived from the declared
        inputs (see `declared_lens_order`).
        """
        lens = getattr(self, LENS_DECLARATION_BY_NAME[name].attribute)
        by_k = current_detections_by_k
```

### caller `graph/observation.py:1-24` (references `Subgraph`)

```python
"""Observation geometry, V1 suppression, and bound graph readout."""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple

import parameters as P
from core.graph_types import Subgraph, anchor_positions_for, edge_params_for
from core.hashing import _detection_sort_key, hash_64
from core.place_key import sig_hash_of
from core.spatial import _pos_dist
from core.types import Detection, EdgeType, TypedSignature, serialize_detection


# =============================================================================
# [PHASE B] B.4 SURROUND SUPPRESSION
# =============================================================================




def _anchor_pos(
```

### caller `graph/observation.py:25-53` (references `Detection`)

```python
    anchor: Any,
    anchor_positions: Optional[Dict[Any, Tuple[float, ...]]],
) -> Optional[Tuple[float, ...]]:
    if not anchor_positions:
        return None
    return anchor_positions.get(anchor)




def surround_suppress(
    dets: FrozenSet[Detection],
    anchor_positions: Dict[Any, Tuple[float, ...]],
    extraction_scale: float,
) -> FrozenSet[Detection]:
    """B.4 non-max suppression of near-duplicate V1 detections.

    Within one lens type, a detection is dropped when a strictly higher
    scoring detection sits within KAPPA_SURROUND_SUPPRESS * extraction_scale
    and is at least as similar (THETA_SURROUND_SUPPRESS).

    [PHASE B] Step 4. The neighbourhood radius is a multiple of the
    extraction quantum, NOT an absolute length: the draft's absolute 1.5
    was in grid-cell units while anchor_positions is in pixels/meters, so
    on the Phase-A grid (min anchor separation 32px) it suppressed nothing
    at all. A non-positive extraction_scale means the observation exposes
    no region radii, so there is no metric neighbourhood to work in and
    the set passes through untouched.
    """
```

### caller `graph/observation.py:54-82` (references `Detection`)

```python
    if not anchor_positions:
        return dets
    if extraction_scale <= 0.0:
        return dets
    sample_pos = next(iter(anchor_positions.values()), None)
    if sample_pos is None:
        return dets
    dims = min(3, len(sample_pos))
    if any(len(p) < dims for p in anchor_positions.values()):
        return dets
    radius = P.KAPPA_SURROUND_SUPPRESS * extraction_scale
    by_k: Dict[str, List[Detection]] = defaultdict(list)
    for d in sorted(dets, key=_detection_sort_key):
        by_k[d.k].append(d)
    kept: Set[Detection] = set()
    for k, group in sorted(by_k.items()):
        group_sorted = sorted(
            group, key=lambda d: (-d.z, hash_64(serialize_detection(d)))
        )
        grid: Dict[
            Tuple[int, ...],
            List[Tuple[TypedSignature, Tuple[float, ...]]],
        ] = defaultdict(list)
        cell_size = radius
        for d in group_sorted:
            pos = _anchor_pos(d.alpha, anchor_positions)
            if pos is None:
                kept.add(d)
                continue
```

### caller `lenses/base.py:1-24` (references `clamp`)

```python
"""Image lens execution, homeostasis, and polarity measurements."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from core.hashing import (  # noqa: F401
    clamp,
    hash_64,
    hash_64_signed,
    serialize_bytes,
    serialize_float,
    serialize_int,
    serialize_set,
    serialize_tuple,
    serialize_value,
)
from core.registries import (  # noqa: F401
    ABSENT,
    CONSTITUTIONAL_RANGES,
    population_from_values,
    population_values_in_span,
```

### caller `lenses/base.py:25-53` (references `Detection`)

```python
)
from core.slots import slot_value  # noqa: F401
from core.slots import slot_names, slot_slice, slot_value  # noqa: F401
from core.schema import UNKNOWN  # noqa: F401
from core.quantize import (  # noqa: F401
    _MAX_BINS,
    _q_linear_safe,
    _q_signed,
    _q_unsigned,
    q_linear,
)
import numpy as np
import parameters as P

from core.types import TypedSignature, Detection
from perception.polar import polar_boundary_fragments
from scipy.ndimage import gaussian_filter


def _second_peak(e: np.ndarray, min_sep: int = 2) -> Tuple[int, int, float]:
    """[AUDIT #13 FIX] Second LOCAL MAXIMUM at least `min_sep` bins away.
    Returns (i1, i2, e2); e2 == 0.0 when no such peak exists.
    """
    n = len(e)
    i1 = int(np.argmax(e))
    best, j2 = 0.0, i1
    for j in range(n):
        if min(abs(j - i1), n - abs(j - i1)) < min_sep:
            continue
```

### caller `lenses/base.py:81-109` (references `serialize_int`)

```python
    "Texture",
    "Position",
    "Onset",
    "Orientation",
    "Polarity",
    "OrientationPol",
)

# [Fix 1 â€” V1 field tiling]
# The 64-default is a global emission cap with no neural analog. V1
# populations tile the visual field densely; selection is by local
# content, not by a fixed population budget. At GRID_N=32 (1024 regions)
# the 64-cap silently windowed 94% of the field to the byte-order-first
# 64 anchors (all presence-EMA responses tied â†’ `_emit`'s top-K
# tie-break fell through to `serialize_tuple([serialize_int(N),
# serialize_value(a)])`, a fixed image-independent subset).
#
# Caps are raised to cover a 64x64 region grid (4096) with headroom for
# every field-tiling V1 lens. `_emit` already reads
# `_LENS_DETECTION_CAPS.get(lens_name, _DEFAULT_LENS_DETECTION_CAP)`
# (lenses.py, _emit), so adding entries here is the entire change.
#
# Self-audit: Position, Motion, Boundary, and Orientation are the same
# class of field-tiling channel. Position feeds DEGREE/TOPOLOGY/CONTACT;
# Motion feeds CO_MOTION; Boundary feeds Rule-2 family resolution;
# Orientation is cap-bound on every raw image (investigation آ§2). All
# four are included here.
_DEFAULT_LENS_DETECTION_CAP = 64  # unchanged; retains legacy semantics
                                  # for event-based lenses (Onset).
```

### caller `lenses/chain_lens.py:33-61` (references `Detection`)

```python
    5 length_bin           graded  0..7    total length / (8 * median_wavelength)

Slot 1 is circular: CONTOUR_PEAK's theta axis is pi-periodic, so the mean is
computed on doubled angles and folded back, and the bin is taken modulo 12 to
satisfy the registry's N/2 range convention (range 6.0 over cycle 12).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import parameters as P
from core.types import (  # noqa: F401
    Detection,
    TypedSignature,
)
from perception.chain_formation import form_chains
from lenses.peak_lens import field_for_observation
from lenses.derived_base import (  # noqa: F401
    HigherLens,
)

K_CHAIN = "PEAK_CHAIN"
CLASS_CHAIN = "PEAK_CHAIN"
RELATION_CHAIN = "CHAIN_PROFILE"

# arity-6 slot bin counts
N_PEAKS_BINS = 16        # slot 0 max, clipped to 15
```

### caller `lenses/chain_lens.py:180-208` (references `Detection`)

```python
        wavelengths = 1.0 / np.maximum(arr, 1e-6)
        wl = float(np.median(wavelengths))
        if not math.isfinite(wl) or wl <= 0.0:
            return None
        return wl

    # -- HigherLens API ---------------------------------------------------
    def step(
        self,
        t: int,
        concept_graph: Any,
        sig_provider: Any,
        anchor_positions: Dict[Any, Tuple[float, ...]],
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]],
        current_detections: Dict[str, List[Detection]],
        extraction_scale: float = 0.0,
        envelope_mask: Optional[
            Tuple[Tuple[float, float, float, float], ...]
        ] = None,
        observation: Optional[Any] = None,
        luminance: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[Detection]:
        if observation is None and luminance is None:
            # Nothing to extract from: neither an observation to inspect
            # nor an image plane. Explicit luminance is sufficient on its
            # own so callers on the region-construction path (which discard
            # the image) can still drive the lens.
            return []
```

### caller `lenses/chain_lens.py:260-288` (references `Detection`)

```python
                        np.asarray(_cplx, dtype=np.float64), peaks,
                        sfs=np.asarray(field["sfs"], dtype=np.float64))
            except Exception:
                orientations = None
            chains = form_chains(peaks, emap, median_wl,
                                 integration=np.asarray(support_field),
                                 sfs=np.asarray(field["sfs"],
                                                dtype=np.float64),
                                 orientations=orientations)
        except ValueError:
            # form_chains raises on a non-positive median wavelength or a
            # malformed end-stop shape; both mean "no usable field".
            return []

        emitted: List[Detection] = []

        # Peak anchor positions are owned by PeakLens, which emits the
        # CONTOUR_PEAK detections and populates anchor_positions itself.
        # This lens READS them (through member_positions in
        # perception.chain_polylines) rather than writing them: a second
        # writer would silently mask an ordering or anchor bug in the owner.

        # CONTOUR_PEAK detections are owned by the earlier PeakLens.
        for ordinal, (members, is_ring) in enumerate(chains):
            self._candidates_evaluated += 1
            if not members:
                continue

            if orientations is not None and len(orientations) == len(peaks):
```

### caller `lenses/corner_lens.py:18-46` (references `_detection_sort_key`)

```python
    1 orient_bin     circular 12   corner-bisector orientation over [0, pi)
    2 prom_bin       graded 0..7   local prominence over [0, pi/2]
    3 scale_bin      graded 0..7   corner arm length / (8 * extraction_scale)

The anchor scheme mirrors the peak/chain one: the corner anchor is derived from
its emission ordinal, so any consumer can compute it, and it lives in the same
far-above-the-pipeline band (`PEAK_ANCHOR_BASE + CORNER_ANCHOR_OFFSET + k`).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import parameters as P
from core.hashing import _detection_sort_key, clamp
from core.registries import population_from_values
from core.types import (  # noqa: F401
    Detection,
    TypedSignature,
)
from lenses.derived_base import HigherLens
from perception.chain_polylines import (
    chain_is_closed,
    order_ring_positions,
)

K_CORNER = "Corner"
CLASS_CORNER = "CORNER"
RELATION_CORNER = "CORNER_PROFILE"
```

### caller `lenses/corner_lens.py:103-131` (references `Detection`)

```python

    def get_diagnostics(self) -> Dict[str, int]:
        diag = super().get_diagnostics()
        diag["emitted_total"] = self._emitted_total
        diag["candidates_evaluated"] = self._candidates_evaluated
        return diag

    def step(
        self,
        t: int,
        concept_graph: Any = None,
        sig_provider: Any = None,
        anchor_positions: Optional[Dict[Any, Tuple[float, ...]]] = None,
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]] = None,
        current_detections: Optional[Dict[str, List[Detection]]] = None,
        extraction_scale: float = 0.0,
        envelope_mask: Optional[Tuple[Tuple[float, float, float, float], ...]] = None,
        observation: Any = None,
        **kwargs: Any,
    ) -> List[Detection]:
        if not anchor_positions or not current_detections:
            return []
        chains = sorted(current_detections.get("PEAK_CHAIN", ()),
                        key=_detection_sort_key)
        if not chains:
            return []

        min_turn = float(P.CORNER_MIN_TURN)
        emitted: List[Detection] = []
```

### caller `lenses/corner_lens.py:197-225` (references `population_from_values`)

```python
                    arm = min(math.hypot(b[0] - a[0], b[1] - a[1]),
                              math.hypot(c[0] - b[0], c[1] - b[1]))
                    arm_frac = arm / (CORNER_FULL_ARM_WAVELENGTHS * extraction_scale)
                    scale_bin = float(_clip_bin(arm_frac, N_GRADED_BINS, 0.0, 1.0))
                else:
                    arm_frac = 0.0
                    scale_bin = 0.0

                slots = (turn_bin, orient_bin, prom_bin, scale_bin)
                # [GRADED POPULATION] The population is built from the
                # CONTINUOUS measurements (the turn magnitude, the bisector
                # orientation, the prominence and the arm fraction), not from
                # the bins: the bins are the lookup key, the activity vector
                # carries the sub-bin position the bin throws away.
                pop = population_from_values("CORNER", (mag, bisector, prom,
                                                         arm_frac))
                anchor = _corner_anchor(ordinal)
                ordinal += 1
                b = pts[k % n]
                if isinstance(anchor_positions, dict):
                    anchor_positions[anchor] = (b[0], b[1])
                emitted.append(Detection(
                    k=K_CORNER,
                    source_layer=1,
                    scale=0,
                    sigma=TypedSignature(
                        kind="CANONICAL",
                        class_=CLASS_CORNER,
                        relation=RELATION_CORNER,
```

### caller `lenses/derived_base.py:1-28` (references `clamp`)

```python
"""lenses/derived_base.py -- extracted from derived.py
(Move 3.5).

MOVE ONLY: whole top-level statements, verbatim.
"""
from __future__ import annotations

import math

import numpy as np
from typing import Any, Dict, List, Optional, Tuple
import parameters as P
from core.hashing import (  # noqa: F401
    clamp,
    hash_64,
    serialize_int,
    serialize_tuple,
)
from core.quantize import (  # noqa: F401
    q_linear,
)
from lenses.derived_common import (  # noqa: F401
    compute_endstopped_map,
)
from core.types import (  # noqa: F401
    Detection,
    TypedSignature,
)
```

### caller `lenses/derived_base.py:46-74` (references `Detection`)

```python
        # and so reached the signature/emission stage. This is the
        # diagnostic that distinguishes "the lens found nothing to work
        # with" (candidates == 0) from "the lens found candidates and threw
        # all of them away" (candidates > 0, emitted == 0) — the second is a
        # bug, the first is usually just a quiet scene.
        self._candidates_evaluated: int = 0

    def step(
        self,
        t: int,
        concept_graph: Any,
        sig_provider: Any,
        anchor_positions: Dict[Any, Tuple[float, ...]],
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]],
        current_detections: Dict[str, List[Detection]],
        extraction_scale: float = 0.0,
        envelope_mask: Optional[
            Tuple[Tuple[float, float, float, float], ...]
        ] = None,
        observation: Optional[Any] = None,
        update_homeostasis: bool = True,
        object_envelope: Optional[
            Tuple[float, float, float, float]
        ] = None,
        scale_level: int = 0,
    ) -> List[Detection]:
        raise NotImplementedError

    def get_diagnostics(self) -> Dict[str, int]:
```

### caller `lenses/derived_base.py:87-115` (references `Detection`)

```python
    Emits ENDSTOPPED detections at termination peaks."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._emitted_total = 0
        self._candidates_evaluated = 0

    def step(
        self,
        t: int,
        concept_graph: Any = None,
        sig_provider: Any = None,
        anchor_positions: Optional[Dict[Any, Tuple[float, ...]]] = None,
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]] = None,
        current_detections: Optional[Dict[str, List[Detection]]] = None,
        extraction_scale: float = 0.0,
        envelope_mask: Optional[Tuple[Tuple[float, float, float, float], ...]] = None,
        observation: Any = None,
        **kwargs: Any,
    ) -> List[Detection]:
        if observation is None:
            return []

        Eg = getattr(observation, "_gabor_complex", None)
        if Eg is None:
            return []

        thetas = getattr(observation, "_gabor_thetas", None)
        sfs = getattr(observation, "_gabor_sfs", None)
```

### caller `lenses/derived_common.py:1-24` (references `carrier_to_tangent`)

```python
"""lenses/derived_common.py -- shared constants and helpers for the derived lenses (Move 3.5, part 2)."""
from __future__ import annotations

import numpy as np
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple, Sequence
import parameters as P
from core.quantize import carrier_to_tangent  # noqa: F401
from core.slots import orientation_theta_radians  # noqa: F401
from core.registries import (  # noqa: F401
    CONSTITUTIONAL_RANGES,
)
from core.types import (  # noqa: F401
    Detection,
    EdgeType,
)
from core.spatial import _pos_dist  # noqa: F401
from perception.depth import (  # noqa: F401
    _extract_member_anchors,
)
from perception.filters import (  # noqa: F401
    _TINY,
```

### caller `lenses/derived_common.py:61-89` (references `JUNCTION_FAMILY_EXTENSIONS`)

```python
# reproduces the shipped behaviour instead of replacing it.


# [U20 LEAD 3] THE JUNCTION FAMILIES.
#
# A junction is not one feature: what a Corner, a T and a Y SHARE is only the
# word "junction"; their presence conditions, content and adjacency patterns
# are different features, so they are separate node kinds.  The generic
# "Junction" kind survives as the RESIDUAL class (two-arm continuations,
# four-arm crossings, five-plus stars, and the reflex three-arm figure) and as
# the compatibility ALIAS in the shared detection dict: every reader that asks
# for `current_detections["Junction"]` gets the union of the families plus the
# residual, so no consumer silently loses junctions.
JUNCTION_FAMILY_KINDS: Tuple[str, ...] = ("Corner", "T", "Y")
from core.junction_families import JUNCTION_FAMILY_EXTENSIONS

#: The residual, non-family junction kind (kept; never removed).
JUNCTION_RESIDUAL_KIND = "Junction"

#: Every kind the JunctionLens can emit.
JUNCTION_EMITTED_KINDS: Tuple[str, ...] = (
    JUNCTION_RESIDUAL_KIND,
) + JUNCTION_FAMILY_KINDS + JUNCTION_FAMILY_EXTENSIONS


_AREA_FROM_SHAPE = bool(getattr(__import__("parameters"), "LENS_AREA_FROM_SHAPE", False))


def _image_area(observation) -> float:
```

### caller `lenses/derived_common.py:263-291` (references `JUNCTION_FAMILY_EXTENSIONS`)

```python
        # required alone -- the lens runs when EITHER is present -- because a
        # modality may offer only one.
        reads=("Orientation", "OrientationPol", "BorderOwnership",
               "PEAK_CHAIN"),
        required=(("Orientation", "OrientationPol"),),
    ),
    # Tier 2 -- 1D structural event (junction families + residual).
    LensInputDeclaration(
        name="Junction",
        attribute="junction_lens",
        # `produces="Junction"` is the ALIAS (families + residual).  The
        # families are emitted under their own kinds and are listed so the
        # contract test can see that the alias is not a lie.
        produces="Junction",
        also_produces=JUNCTION_FAMILY_KINDS + JUNCTION_FAMILY_EXTENSIONS,
        # [U21 LEAD 1] the polarised family too: its pattern edges
        # (ORIENTATION_BEND / ORIENTATION_JUNCTION) are laid over it.
        reads=("Orientation", "OrientationPol"),
        required=(("Orientation", "OrientationPol"),),
    ),
    # Tier 2 -- 1D structural event.
    LensInputDeclaration(
        name="Corner",
        attribute="corner_lens",
        produces="Corner",
        reads=("PEAK_CHAIN",),
        required=(("PEAK_CHAIN",),),
    ),
    # Tier 2 -- 1D structural event: a terminated ridge.
```

### caller `lenses/keypoints.py:622-650` (references `TypedSignature`)

```python

    Quantised so that the SAME feature seen from another view lands in the same
    bin: orientation to pi/12, coherence to quarters, scale to its sigma index,
    kind to its own slot.  This is what `identity` reads, so it must be stable
    under small pose change and MUST NOT carry position.

    [M16] The bins are an INDEX, not a verdict.  This class name is not a key in
    the registries (`core/registries.py:1540`), so with the flag off the graded
    kernel is never reached and a keypoint pair scores 1.0 on bin equality and
    0.0 on one bin of difference -- a 15 deg rotation is one bin.  Under
    `KP_GRADED_SIMILARITY` the class gets a constitution
    (`core/keypoint_classes.py`) and the same tuple is compared by the kernel
    every other class uses; `KP_GRADED_VARIANT` selects the theta tuning width.
    """
    from core.types import TypedSignature
    from core import keypoint_classes as _KPC
    _KPC.maybe_register()
    th = float(p.theta) % np.pi
    return TypedSignature(
        kind="CANONICAL",
        class_=LENS_OF_KIND.get(p.kind, "Keypoint"),
        quantized=(float(_q(th, 0.0, np.pi, THETA_BINS)),
                   float(_q(p.coherence, 0.0, 1.0, COHERENCE_BINS)),
                   float(round(float(p.scale) / max(float(getattr(p, "fe_scale", 1.0)), 1e-9), 3)),
                   float(KIND_INDEX.get(p.kind, 3)),
                   float(p.dim)),
        population=_KPC.population_of(p),
    )

```

### caller `lenses/keypoints.py:678-706` (references `Detection`)

```python


def anchor_of(p: Keypoint, idx: int) -> Tuple[Any, ...]:
    """A unique, hashable anchor key for a keypoint (never an int region id)."""
    return ("kp", str(p.kind), int(idx))


def as_detections(image: Any, t: int = 0, **kw: Any) -> Tuple[List[Any], Dict[Any, Tuple[float, float, float]]]:
    """(detections, anchor -> position) for one image.

    The position map is the part that makes the writer real: the binder looks a
    node's position up by its anchor, so every keypoint hands it its own
    sub-pixel (x, y) with z = 0.
    """
    from core.types import Detection
    pts = detect(image, **kw)
    dets: List[Any] = []
    pos: Dict[Any, Tuple[float, float, float]] = {}
    # [M38 / F6] z IS A SALIENCE, SO IT MUST BE ON ONE SCALE.  `z = p.resp` handed the binder a
    # Harris response (order 1e-2), a LoG magnitude (order 1e1) and a gradient magnitude (order
    # 1e-1) as if they were the same quantity: a blob outranked every corner by three orders of
    # magnitude for no reason but its units.  Each kind is divided by its own maximum, so z is the
    # detection's strength RELATIVE TO ITS OWN KIND and a cross-kind comparison is meaningful.
    _zmax: Dict[str, float] = {}
    for _p in pts:
        _zmax[_p.kind] = max(_zmax.get(_p.kind, 0.0), abs(float(_p.resp)))
    for i, p in enumerate(pts):
        a = anchor_of(p, i)
        pos[a] = (float(p.x), float(p.y), 0.0)
```

### caller `lenses/peak_lens.py:1-28` (references `Detection`)

```python
"""V1 peak lens. Owns the contour-field cache and emits CONTOUR_PEAK only.

Peak i in the field's original order has anchor PEAK_ANCHOR_BASE + i. The
field's order is never re-sorted when allocating anchors: chain membership
indexes that same list. Position is stored outside the arity-8 signature.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import parameters as P
from core.types import Detection
from perception.contour_field import field_from_luminance, field_fingerprint
from perception.contour_peak import peaks_to_contour_peak_detections
from lenses.derived_base import HigherLens


def _field_key(lum: np.ndarray) -> Tuple:
    """(shape, content hash, parameter fingerprint) for the field cache.

    [BUG-03 / A6] The observation-attached cache must not hand a grayscale run
    the field built from a colour run (or vice versa), so the key folds in the
    exact input luminance, not just observation identity.
    """
    h = hashlib.blake2b(np.ascontiguousarray(lum).tobytes(), digest_size=16).digest()
    return (lum.shape, h, field_fingerprint())
```

### caller `lenses/peak_lens.py:66-94` (references `Detection`)

```python
            if key is not None:
                observation._contour_field_cache_key = key
        except (AttributeError, TypeError):
            pass
    return field


class PeakLens(HigherLens):
    """First-stage peak detections; chain formation belongs exclusively to V2."""

    def step(
        self, t: int, concept_graph: Any, sig_provider: Any,
        anchor_positions: Dict[Any, Tuple[float, ...]],
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]],
        current_detections: Dict[str, List[Detection]],
        extraction_scale: float = 0.0, envelope_mask: Any = None,
        observation: Any = None, luminance: Any = None, **kwargs: Any,
    ) -> List[Detection]:
        field = field_for_observation(observation, luminance)
        if field is None:
            return []
        peaks = field.get("peaks") or []
        if len(peaks) >= int(P.CHAIN_ANCHOR_OFFSET):
            raise ValueError("peak count collides with chain anchor range")
        # The adapter uses the field's exact list order when index-addressing.
        next_index = iter(range(len(peaks)))
        def allocate(y: int, x: int) -> int:
            return int(P.PEAK_ANCHOR_BASE) + next(next_index)
        out = peaks_to_contour_peak_detections(
```

### caller `lenses/v2.py:3-31` (references `salted_sig_hash`)

```python

MOVE ONLY: whole top-level statements, verbatim.
"""
from __future__ import annotations

import numpy as np
import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple
import parameters as P

import lenses._anchors as _anchors  # [M36/AUDIT-C2]
_LENS_ANCHOR_RES = bool(getattr(__import__("parameters"), "LENS_ANCHOR_RESOLUTION", False))
from perception.ownership import ownership_signed
from core.place_key import salted_sig_hash  # noqa: F401
from core.hashing import (  # noqa: F401
    _detection_sort_key,
    _node_signature_hash,
    clamp,
    serialize_tuple,
    serialize_value,
)
from core.slots import (  # noqa: F401
    orientation_theta,
    orientation_theta_radians,
)
from core.quantize import (  # noqa: F401
    _q_signed,
    _q_unsigned,
```

### caller `lenses/v2.py:32-60` (references `EdgeType`)

```python
    q_linear,
)
from core.quantize import _aang, carrier_to_tangent  # noqa: F401
from core.registries import (  # noqa: F401
    ABSENT,
    is_absent,
    POPULATION_SLOTS,
    population_from_values,
    population_values_in_span,
    quantise,
    slot_spec,
)
from core.types import (  # noqa: F401
    Detection,
    EdgeType,
    TypedSignature,
)
from core.spatial import _pos_dist  # noqa: F401
from lenses.derived_common import (  # noqa: F401
    JUNCTION_FAMILY_KINDS,
    JUNCTION_RESIDUAL_KIND,
    _JUNCTION_CANONICAL_BINS,
    _arm_tangent_stats,
    _collect_continuity_neighbours,
    _contour_measurements,
    _contour_slots_from_measurements,
    qi,
)
from lenses.derived_base import (  # noqa: F401
```

### caller `lenses/v2.py:270-298` (references `Detection`)

```python
        self._candidates_evaluated = 0

    def get_diagnostics(self) -> Dict[str, int]:
        # [A4#11] the two retired counters (never incremented) are gone.
        return {
            "emitted_total": self._emitted_total,
            "skipped_no_boundary": self._skipped_no_boundary,
            "skipped_nonfinite": self._skipped_nonfinite,
            "candidates_evaluated": self._candidates_evaluated,
        }

    def _emit_fragment_ownership(
        self,
        t: int,
        current_detections: Dict[str, List[Detection]],
        anchor_positions: Dict[Any, Tuple[float, ...]],
        extraction_scale: float,
        observation: Optional[Any],
    ) -> List[Detection]:
        """[ROUND 10 / C] One BORDER_OWNERSHIP per chain member (edge fragment).

        The signed slot is a SIGNED LINEAR scalar: + means the owner (figure) is
        on the LEFT of the chain's travel direction, magnitude is the confidence,
        near zero is ambiguous. The `neighbor` rho role names the occlusion
        (divergent) fragment; `partner` names the same-figure fragment. The
        binder turns those into a negative OCCLUSION and a positive
        EDGE_BORDER_OWNERSHIP respectively.
        """
        chain_dets = (current_detections or {}).get("PEAK_CHAIN", [])
```

### caller `lenses/v4.py:4-32` (references `salted_sig_hash`)

```python
MOVE ONLY: whole top-level statements, verbatim.
"""
from __future__ import annotations

import numpy as np
import math
import itertools
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple
import parameters as P

import lenses._anchors as _anchors  # [M36/AUDIT-C2]
from lenses.v2 import edge_association_strength  # [D15]
_LENS_ANCHOR_RES = bool(getattr(__import__("parameters"), "LENS_ANCHOR_RESOLUTION", False))
from core.place_key import salted_sig_hash  # noqa: F401
from core.hashing import (  # noqa: F401
    _detection_sort_key,
    _node_signature_hash,
    clamp,
    hash_64,
    serialize_int,
    serialize_tuple,
    serialize_value,
)
from core.quantize import _aang, _opens_toward, carrier_to_tangent  # noqa: F401
from core.types import (  # noqa: F401
    Detection,
    EdgeType,
    TypedSignature,
```

### caller `lenses/v4.py:34-62` (references `soft_bump_from_value`)

```python
from core.registries import (  # noqa: F401
    ABSENT,
    is_absent,
    POPULATION_SLOTS,
    get_population_axes,
    population_axis,
    population_for_bins,
    population_for_slot_value,
    population_from_named_vectors,
    population_from_values,
    population_slot_vector,
    quantise,
    slot_axes,
)
from core.population import soft_bump_from_value  # noqa: F401
from core.slots import slot_slice, slot_value  # noqa: F401
from perception.contour_field import field_from_luminance  # noqa: F401
from perception.chain_flanks import planes_from_rgb  # noqa: F401
from perception.interior_field import (  # noqa: F401
    interior_field_for,
    interior_weighted_sample,
)
from perception.rich import (  # noqa: F401
    texture_richness,
)
from perception.depth import (  # noqa: F401
    _extract_member_anchors,
    spatial_clustering,
)
```

### caller `lenses/v4.py:68-96` (references `POPULATION_SLOTS`)

```python
    polyline_shape_descriptor,
    contour_self_symmetry,
    match_templates,
    qi,
    qi_circ,
    sample_curvature_profile,
)
from lenses.derived_base import (  # noqa: F401
    HigherLens,
)

# [UNIT TABLE] The unit tables of the classes this module emits, looked up BY
# NAME, so the bins path and the graded population read the SAME declaration
# of every quantity (unit, span, level count, quantiser).
_SURFACE_SPEC = {s.name: s for s in POPULATION_SLOTS["SURFACE_PATCH"]}
# [O2] The CONTOUR curvature SEQUENCE, by name.  The 20 signed-curvature
# levels of a contour chain, in slot order.
_CONTOUR_CURV_SEQUENCE = tuple(f"curv{k}" for k in range(20))
_CURVE_COMPLEX_SPEC = {s.name: s for s in POPULATION_SLOTS["CURVE_COMPLEX"]}
_REGION_SHAPE_SPEC = {s.name: s for s in POPULATION_SLOTS["REGION_SHAPE"]}
_ILLUSORY_SPEC = {s.name: s for s in POPULATION_SLOTS["ILLUSORY_CONTOUR"]}


_AREA_FROM_SHAPE = bool(getattr(__import__("parameters"), "LENS_AREA_FROM_SHAPE", False))


def _image_area(observation) -> float:
    """[M36/AUDIT-B1] THE FRAME AREA, FROM THE ATTRIBUTE THE FRAME ACTUALLY HAS.

```

### caller `matching/m70/bundle3d.py:8-36` (references `READOUT_DIMS`)

```python
import numpy as np

try:
    from matching.m70.camera_adapter import CameraPose as _CameraPose
    from matching.m70.camera_adapter import validate_rotation as \
        _validate_rotation
except Exception:  # standalone module use: tag path only
    _CameraPose = None
    _validate_rotation = None

#: [Build M] public re-export (None only in standalone module use).
CameraPose = _CameraPose

try:
    from matching.m70.contracts import (CHANNELS, READOUT_DIMS,
                                        PlaceReadouts,
                                        descriptor_version_for_dims)
except ModuleNotFoundError as exc:
    if exc.name not in ('matching', 'matching.m70', 'matching.m70.contracts'):
        raise
    CHANNELS = ('BOUNDARY', 'COLOUR', 'SURFACE', 'STRUCTURE')
    READOUT_DIMS = dict(zip(CHANNELS, (58, 61, 33, 29)))  # [Part 4 extended dims]
    #: [Part 3] v1-only fallback (READOUT_DIMS_V2 deleted with v2).

    def descriptor_version_for_dims(dims):
        got = {ch: int(dims.get(ch, -1)) for ch in CHANNELS}
        if got == READOUT_DIMS:
            return "v1"
        raise ValueError("readout dims do not match any descriptor version")
```

### caller `matching/m70/bundle3d.py:131-159` (references `descriptor_version_for_dims`)

```python
            raise ValueError('invalid repetition count')
        object.__setattr__(self, 'distinct_view_ids', views)
        if len(self.observable_mask) != len(CHANNELS) or not all(
                isinstance(b, bool) for b in self.observable_mask):
            raise ValueError('expected four channel flags')
        if not all(isinstance(p, str) for p in self.provenance):
            raise ValueError('expected provenance tags')
        if self.z_frame_view_id is not None and (
                not isinstance(self.z_frame_view_id, str) or not self.z_frame_view_id):
            raise ValueError('invalid z_frame_view_id')
        for name in ('observable_mask', 'provenance', 'summary_sig', 'summary_mask'):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        #: [Build F3 / #12] accept EITHER descriptor version: the four
        #: slots must jointly match v1 or v2 dims exactly (mixed-slot
        #: bundles fail loud via `descriptor_version_for_dims`).
        _dims = {ch: len(tuple(map(float, getattr(self, ch.lower()))))
                 for ch in CHANNELS}
        try:
            _version = descriptor_version_for_dims(_dims)
        except ValueError:
            raise ValueError('invalid slot dims: %r' % (_dims,))
        _expected = READOUT_DIMS  #: [Part 3] v1-only
        for ch in CHANNELS:
            name = ch.lower()
            v = tuple(map(float, getattr(self, name)))
            if len(v) != _expected[ch] or not all(map(isfinite, v)):
                raise ValueError('invalid slot: ' + name)
            object.__setattr__(self, name, v)

```

### caller `matching/m70/continuity.py:1-15` (references `Place`)

```python
"""[M70 / Item 3] Four channel continuity graphs over identical Place IDs.

Replaces placement_join's uniform 12-NN channel graphs (and their mod-pi /
floor(distance) frame bugs) with four TYPED, channel-specific continuity
geometries built over one view's shared Place map:

  BOUNDARY  contour_collinear / contour_cocircular / corner_turn /
            junction_link / parallel_edge -- weights decay continuously
            with gap length and implied turning angle.
  COLOUR    colour_smooth / colour_continues (which opponent chromaticity
            continues along the chord) / contrast_step (signed a*, b* jump).
  SURFACE   texture_consistent / shading_continuity (axial normal agreement)
            / fold_step / texture_boundary (graded roughness/activity steps).
  STRUCTURE part_offset (long-range normalized offsets) / radial_layout /
            bilateral_symmetry.
```

### caller `matching/m70/continuity.py:20-48` (references `KERNEL_MODE`)

```python
field was REMOVED: within one map every Place shares the support, so the
"cross-map" formula could only ever emit a dead 0.0 -- a real cross-map
scale term belongs to a future cross-map matcher, not here.  The four kind
vocabularies are pairwise disjoint (the distinct-typed-edges gate), and every
graph carries exactly the map's Place IDs (``contracts.assert_shared_place_ids``).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import frontend
from matching.m70.contracts import (CHANNELS, KERNEL_MODE, KERNEL_MODES,
                                    READOUT_TEMPERATURE,
                                    ChannelGeometry, GeometryEdge, PlaceMap,
                                    PlaceReadouts)

TWO_PI = 2.0 * math.pi

#: [v2.1] absolute physical minimums for step decisions (Lab units and
#: activity/roughness units).  The view-internal 75th percentile is kept
#: only as an adaptive upper part; these floors stop a uniform object from
#: turning sensor noise into a full-strength step kind.
COLOUR_STEP_MIN_LAB: float = 8.0
SURFACE_ROUGH_STEP_MIN: float = 0.10
SURFACE_ACT_STEP_MIN: float = 0.05
#: [Build O audit] v2 step floors are the PURE absolute thresholds (no
```

### caller `matching/m70/continuity.py:140-168` (references `TWO_PI`)

```python
#: designation + sampling for the cross-view discrimination gate.
DISC_SAMPLES: int = 40
DISC_RANDOMS: int = 10
#: [AUDIT 5] STRUCTURE (r_norm, theta) is EXCLUDED from the discrimination
#: verdict: the positives are designated by exactly those object-centered
#: coordinates, so scoring with STRUCTURE would be circular.  The other three
#: separable channels carry the test.
EVAL_CHANNELS: Tuple[str, ...] = ("BOUNDARY", "COLOUR", "SURFACE")
#: step-branch thresholds are the pairwise 75th percentile of the view
#: (deterministic, view-internal -- not a tuned constant).
STEP_PERCENTILE: float = 75.0


def _wrap(a: float) -> float:
    return a % TWO_PI


def _axial_diff(a: float, b: float) -> float:
    """Axial (mod pi) distance between two orientations, in [0, pi/2]."""
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)


def _wrap_signed_pi(a: float, b: float) -> float:
    """Signed (b - a) folded to (-pi, pi]."""
    return (b - a + math.pi) % TWO_PI - math.pi



```

### caller `matching/m70/correspondence.py:1-15` (references `Place`)

```python
"""[M70 / Item 4] ONE shared Place A -> Place B correspondence for a view pair.

Sparse proposals vote pose families; the top families are refined into a
single shared alignment scored by combined separable Place similarity PLUS the
four typed continuity geometries; every channel is then scored at THAT SAME
shared pair set -- binding comes free, with no CrossChannelBridge and no
per-channel re-alignment.

Pose tolerance (the ETH-80 45-90 degree rule): the warp is a 6-parameter
affine (rotation + ANISOTROPIC x/y scale + bounded shear/translation), so
out-of-plane views compress one axis without being rejected by a rigid-2D
model.  ``SharedAlignment`` stores the decomposed rotation, sx/sy, translation
and a tilt estimate ``arccos(min/max scale)`` in degrees.
"""
from __future__ import annotations
```

### caller `matching/m70/correspondence.py:19-47` (references `KERNEL_MODE`)

```python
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
#: [root-cause fix] more families evaluated + an always-included upright
#: seed so a split/low-vote rot=0 peak can never be dropped while a noise
#: cell (or an antipodal cell that concentrates on generic channels) wins
#: the raw Hough sum.
TOP_FAMILIES: int = 5
```

### caller `matching/m70/correspondence.py:95-123` (references `GeometryEdge`)

```python
#: <= MAX_AFFINE_COND and the implied shear angle <= MAX_SHEAR_DEG; steps
#: outside are rejected like mirror/degenerate fits.
MAX_AFFINE_COND: float = 4.0
MAX_SHEAR_DEG: float = 60.0
#: Huber IRLS parameters (robust refinement downweights outlier pairs).
IRLS_ITERS: int = 3
IRLS_DELTA: float = 1.345
SIGNED_EDGE_KEYS = frozenset({"d_opponent_a", "d_opponent_b",
                              "continue_dir", "bend_sign",
                              #: [Audit] border-ownership sides are SIGNED
                              #: ownership (figure side = sign), emitted by
                              #: continuity as border_own_i/j; they previously
                              #: fell into the magnitude branch (tol 1.0).
                              "border_own_i", "border_own_j"})
#: exact-value cache for immutable GeometryEdge.extra tuples -> dict view.
_EXTRA_DICT_CACHE: Dict[Any, Dict[str, float]] = {}
#: edge-extra magnitude tolerances (units of each key).
EDGE_MAGNITUDE_TOLS: Dict[str, float] = {
    "turn_rad": math.pi / 4.0, "normal_agree": 0.25, "gap_n": 1.0,
    "delta_e": 30.0, "d_l": 30.0, "d_chroma": 30.0, "step": 1.0,
    "chroma_share": 0.5, "curv_agree": 1.0, "sin_chord": 1.0,
    "reciprocal": 1.0, "d_r": 0.10, "d_theta": math.pi / 4.0,
    "mirror_err": math.pi / 6.0,
}
#: [v2.1] d_opponent_a/b neutral deadband: a near-achromatic jump (|v| < 1.0
#: Lab unit or |w| < 1.0) scores 0.5 instead of flipping sign to a hard 0.0
#: that would destroy the whole edge product.
OPPONENT_DEADBAND: float = 1.0

```

### caller `matching/m70/dorsal.py:9-37` (references `GeometryEdge`)

```python
TOP_K = 8


def angle(y, x, frame=0.):
    return ((atan2(y, x)-frame) % tau) % tau


def _clip(c):
    if not isfinite(c):
        raise ValueError('nonfinite confidence')
    return max(0., min(1., float(c)))


try:
    from matching.m70.contracts import (CHANNELS, GeometryEdge, Place, PlaceMap,
                                        PlaceReadouts, SharedAlignment)
    if not hasattr(GeometryEdge, 'schema'):
        from matching.m70 import contracts as _contracts
        GeometryEdge.schema = _contracts.SCHEMA_EDGE
except ModuleNotFoundError as exc:
    if exc.name not in ('matching', 'matching.m70', 'matching.m70.contracts'):
        raise
    CHANNELS = ('BOUNDARY', 'COLOUR', 'SURFACE', 'STRUCTURE')

    @dataclass(frozen=True)
    class Place:
        place_id: str
        view_id: str
        object_id: str
```

### caller `matching/m70/dorsal.py:41-69` (references `Place`)

```python
        extent: float
        frame_angle: float
        r_norm: float
        theta: float
        curvature_norm: float
        n_rings: int
        n_sectors: int
        z: float = 0.
        sigma_z: float = 0.
        observable_z: bool = False

        def __post_init__(self):
            if not (self.extent > 0 and self.r_norm >= 0 and 0 <= self.theta < tau
                    and 0 <= self.frame_angle < tau):
                raise ValueError('invalid Place geometry')
            object.__setattr__(self, 'observable_z', bool(self.observable_z))

        def to_dict(self):
            return vars(self).copy()

        @classmethod
        def from_dict(cls, d):
            return cls(**dict(d, anchor=tuple(d['anchor']), centroid=tuple(d['centroid'])))

    #: [Build F2 + 1B.3] v1-only fallback dims, mirroring
    #: contracts.READOUT_DIMS_V1 (extended 58/61/33/29); the deleted
    #: v2 descriptor's atomic dims (17/8/10/24) are gone for good.
    READOUT_DIMS = {'BOUNDARY': 58, 'COLOUR': 61, 'SURFACE': 33, 'STRUCTURE': 29}

```

### caller `matching/m70/dorsal.py:81-109` (references `READOUT_DIMS`)

```python
                raise ValueError('place_id must be a non-empty string')
            for ch, dim in READOUT_DIMS.items():
                name = ch.lower()
                v = tuple(map(float, getattr(self, name)))
                if len(v) != dim:
                    raise ValueError(
                        'invalid readout: ' + ch + ' (dorsal fallback is '
                        'v1-only: expected %d dims, got %d; use contracts '
                        'for descriptor v2)' % (dim, len(v)))
                if not all(map(isfinite, v)):
                    raise ValueError('invalid readout: ' + ch)
                object.__setattr__(self, name, v)

        def channel(self, name):
            if name not in READOUT_DIMS:
                raise KeyError('unknown channel %r' % (name,))
            return getattr(self, name.lower())

        def to_dict(self):
            return dict(vars(self), schema=self.schema)

        @classmethod
        def from_dict(cls, d):
            data = dict(d)
            if data.pop('schema', None) != cls.schema:
                raise ValueError('wrong readout schema')
            return cls(**data)

    @dataclass(frozen=True)
```

### caller `matching/m70/placemap.py:1-15` (references `Place`)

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
```

### caller `matching/m70/placemap.py:16-44` (references `Place`)

```python

Fovea hook (M70 v2 / section 7): ``region=(cx, cy, extent)`` restricts the
active anchor population (and therefore ``object_frame``) to a disk of
radius ``extent / 2`` around ``(cx, cy)``. ``region=None`` uses the full view.

Readout layout (fixed; ``contracts.READOUT_DIMS`` pins the four separable
vectors and ``contracts.READOUT_SCALES`` the fixed physical cross-image scales):
  BOUNDARY  24 sector gradient densities + corner presence + junction
            presence + SIGNED figure-side border ownership + scale-
            normalized signed isophote curvature + T-junction (occlusion)
            presence + 3D-vertex (Y/L/ARROW) presence + contour termination
            presence + 8 axial oriented-energy bins                       = 39
  COLOUR    48 sector (a*, b*) pairs + circular chroma-EDGE orientation
            (cos 2theta, sin 2theta, coh; double-angle, rotated into the
            Place canonical frame) + anchor Lab (L, a*, b*) + coarse
            low-frequency colour (L* mean, L* contrast, coarse chroma mean)
                                                                        = 57
  SURFACE   24 sector dense-activity + roughness + isotropy + mean
            activity + mean coh + cos2phi/sin2phi (fold/chroma-edge
            orientation double-angle, also canonical-frame relative) +
            smooth-shading gradient (magnitude, frame-relative dir cos,
            dir sin)                                                    = 33
  STRUCTURE radius + axial canonical cos/sin + local landmark density +
            elongation + directional dispersion + radial alignment      = 7

[M70 v2] BOUNDARY slot 26 is now the SIGNED figure-side ownership in [-1, 1]
(mean decoded signed ownership of nearby BORDER_OWNERSHIP detections; +1 =
figure on the directed side, -1 = the named neighbour/ground side, 0.0 =
absent).  This changes slot semantics, so readout schema is v2 and every
```

### caller `matching/m70/placemap.py:52-80` (references `TWO_PI`)

```python

import numpy as np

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
```

### caller `matching/m70/placemap_frame.py:3-31` (references `COLOUR_CONSTANCY_MODES`)

```python
Verbatim move from matching/m70/placemap.py: object frame,
figure-weight frame, ``active_anchors`` and coverage/gate helpers.
(The b2_proposers frame-exclusion lives in build_place_map, which
stays in the placemap.py facade.)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import frontend
from matching.m70 import contracts as CT
from matching.m70.contracts import (COLOUR_CONSTANCY_MODES, READOUT_DIMS,
                                    READOUT_SCALES, Place, PlaceMap,
                                    PlaceReadouts)
from .placemap_v2_precompute import (TWO_PI, PLACE_TARGET, PLACE_MIN, PLACE_MAX, SUPPORT_FRAC, N_RINGS, N_SECTORS, COVERAGE_GATE, COUNT_VARIATION_MAX, OBJECT_CORE_FRAC, MIN_SEP_LADDER, MIN_SEP_RELAXED_FRAC, SECTOR_CENTERS, RING_RADII, BOUNDARY_DIM, COLOUR_DIM, SURFACE_DIM, STRUCTURE_DIM, SMOOTH_SIGMA_FRAC, RADIAL_R_NORM_MAX, POLARITY_COHERENCE_MIN, RADIAL_BLEND_LO, RADIAL_BLEND_HI, CURVATURE_COHERENCE_MIN, CURVATURE_GRAD_MIN, RGH_FLOOR, ISOTROPY_SHRINK, ORIENT_BINS, _FAMILY_BY_CLASS, _FAMILY_PRIORITY)
from .placemap_v2_precompute import (
    FIGURE_BORDER_DELTA_E, FIGURE_BORDER_FRAC, FIGURE_BORDER_INLIER_FRAC,
    FIGURE_PIXEL_EPS, FIGURE_PIXEL_MIN_COUNT, FIGURE_RAMP_LO,
    FIGURE_RAMP_MIN_HI, GRID_MAX_NODES, GRID_SCALE_INDEX, GRID_SITE_FACTOR,
    _rgb_to_lab, _uniform_border_stats)
from .placemap_readouts import _sample


def figure_weight_map(img: np.ndarray
                      ) -> Tuple[np.ndarray, bool]:
    """Return ``(weight_map, uniform_border)`` for one RGB view.
```

### caller `matching/m70/placemap_frame.py:132-160` (references `Place`)

```python
    c = np.sum(pts * wts[:, None], axis=0) / tot
    r = np.linalg.norm(pts - c, axis=1)
    order = np.argsort(r, kind="mergesort")
    cum = np.cumsum(wts[order]) / tot
    p90_i = int(np.searchsorted(cum, 0.90))
    p90 = float(r[order[min(p90_i, len(order) - 1)]])
    extent = max(2.0 * p90, 8.0)
    return c, extent, p90 * OBJECT_CORE_FRAC


def _place_figure_weight(fig_map: np.ndarray, uniform_border: bool,
                         x: float, y: float, support_r: float,
                         border_own: float = 0.0,
                         interior_map: Optional[np.ndarray] = None) -> float:
    """Soft mean figure map in the Place support disk.

    When the frame backdrop is uniform, the map's disk mean is combined with
    signed border ownership (when a nearby BORDER_OWNERSHIP measurement
    exists) as an interior cue.  A non-uniform border previously abstained
    -> 1.0; [Part 4] the enclosure interior field now unconditionally
    replaces that abstention (verified non-saturating; see
    runner._l8_interior_map): ``enc_disk`` is the interior-map disk mean; a
    strong border-ownership signal (|own| > 0.125) blends it
    70/30 with the ownership term.  Missing/mismatched interior
    maps abstain to 1.0 exactly like legacy.  This touches ONLY
    the returned figure_weight -- never BOUNDARY/SURFACE/STRUCTURE
    descriptors or edge weights.
    """
    if not uniform_border:
```

### caller `matching/m70/placemap_frame.py:321-349` (references `PlaceMap`)

```python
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
```

### caller `matching/m70/placemap_readouts.py:2-30` (references `COLOUR_CONSTANCY_MODES`)

```python

Verbatim move from matching/m70/placemap.py: ``_readouts_for``,
``_boundary_extended``, ``_structure_extended`` and the
colour/surface readout helpers.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import frontend
from matching.m70 import contracts as CT
from matching.m70.contracts import (COLOUR_CONSTANCY_MODES, READOUT_DIMS,
                                    READOUT_SCALES, Place, PlaceMap,
                                    PlaceReadouts)
from .placemap_v2_precompute import (TWO_PI, PLACE_TARGET, PLACE_MIN, PLACE_MAX, SUPPORT_FRAC, N_RINGS, N_SECTORS, COVERAGE_GATE, COUNT_VARIATION_MAX, OBJECT_CORE_FRAC, MIN_SEP_LADDER, MIN_SEP_RELAXED_FRAC, SECTOR_CENTERS, RING_RADII, BOUNDARY_DIM, COLOUR_DIM, SURFACE_DIM, STRUCTURE_DIM, SMOOTH_SIGMA_FRAC, RADIAL_R_NORM_MAX, POLARITY_COHERENCE_MIN, RADIAL_BLEND_LO, RADIAL_BLEND_HI, CURVATURE_COHERENCE_MIN, CURVATURE_GRAD_MIN, RGH_FLOOR, ISOTROPY_SHRINK, ORIENT_BINS, _FAMILY_BY_CLASS, _FAMILY_PRIORITY)
from .placemap_v2_precompute import V2_LOG_EPS, _snr_valid_mask

def _family(class_name: str) -> str:
    return _FAMILY_BY_CLASS.get(str(class_name).upper(), "sample")


_JUNCTION_RAW = frozenset({"T", "TJUNCTION", "T-JUNCTION", "Y", "L",
                           "ARROW", "YJUNCTION", "LJUNCTION"})

def _sig_family(sig) -> str:
    """Family from a graph signature ``(Detection.k, TypedSignature)``.
```

### caller `matching/m70/placemap_readouts.py:111-139` (references `TWO_PI`)

```python
    if not len(wx):
        return None, 0.0
    mx = float(wx.mean())
    my = float(wy.mean())
    l11 = float((wx * wx).mean())
    l22 = float((wy * wy).mean())
    l12 = float((wx * wy).mean())
    tr = l11 + l22
    if tr <= 1e-12:
        return None, 0.0
    disc = math.sqrt(max((l11 - l22) ** 2 + 4.0 * l12 * l12, 0.0))
    coherence = float(min(max(disc / tr, 0.0), 1.0))
    if mx == 0.0 and my == 0.0:
        return None, coherence
    return math.atan2(my, mx) % TWO_PI, coherence


def _directed_frame(ax: float, ay: float, cx: float, cy: float, *,
                    r_norm: float = 1.0, polarity: Any = None,
                    coherence: Any = None) -> float:
    """The Place's DIRECTED frame axis, canonical [0, 2*pi).

    [AUDIT 3] Near the object centroid (r_norm < RADIAL_R_NORM_MAX) the
    outward radial is a short lever -- atan2(dy, dx) flips under sub-support
    translation.  There gradient POLARITY wins when the local structure
    coherence clears POLARITY_COHERENCE_MIN; low coherence falls back to the
    radial axis; a degenerate radial falls back to polarity, else 0.  Any
    replacement must still return a directed [0, 2*pi) angle -- never mod pi.
    """
```

### caller `matching/m70/placemap_readouts.py:141-169` (references `TWO_PI`)

```python
    if dx == 0.0 and dy == 0.0:
        return (float(polarity) % TWO_PI) if polarity is not None else 0.0
    radial = math.atan2(dy, dx) % TWO_PI
    if (polarity is not None and coherence is not None
            and coherence >= POLARITY_COHERENCE_MIN):
        r = float(r_norm)
        if r <= RADIAL_BLEND_LO:
            return float(polarity) % TWO_PI
        if r < RADIAL_BLEND_HI:
            #: [v2.1] smooth circular blend (atan2 of weighted cos/sin):
            #: weight_polarity goes 1 -> 0 across [0.06, 0.24].
            u = (r - RADIAL_BLEND_LO) / (RADIAL_BLEND_HI - RADIAL_BLEND_LO)
            u = u * u * (3.0 - 2.0 * u)             # smoothstep
            w = 1.0 - u
            pol = float(polarity) % TWO_PI
            vx = w * math.cos(pol) + (1.0 - w) * math.cos(radial)
            vy = w * math.sin(pol) + (1.0 - w) * math.sin(radial)
            if math.hypot(vx, vy) > 1e-12:
                return math.atan2(vy, vx) % TWO_PI
    return radial


def _box_mean(arr: np.ndarray, ix: int, iy: int) -> float:
    """Mean of the 3x3 box centred on (ix, iy), edge-clamped -- the light
    local smoothing [audit 1D] for anchor-point Lab reads."""
    h, w = arr.shape[:2]
    x0, x1 = max(int(ix) - 1, 0), min(int(ix) + 2, w)
    y0, y1 = max(int(iy) - 1, 0), min(int(iy) + 2, h)
    return float(arr[y0:y1, x0:x1].mean())
```

### caller `matching/m70/placemap_v2_precompute.py:3-31` (references `COLOUR_CONSTANCY_MODES`)

```python
Verbatim move from matching/m70/placemap.py.  Hosts the module
constants block (lowest sibling in the dependency order) and the
colour/precompute stack feeding placemap_frame/placemap_readouts.
``_view_precompute`` here is the golden-v2 bit-identity surface.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import frontend
from matching.m70 import contracts as CT
from matching.m70.contracts import (COLOUR_CONSTANCY_MODES, READOUT_DIMS,
                                    READOUT_SCALES, Place, PlaceMap,
                                    PlaceReadouts)

TWO_PI = 2.0 * math.pi

#: map-size contract (~100-200 Places per view; greedy fills to the target).
PLACE_TARGET: int = 150
PLACE_MIN: int = 100
PLACE_MAX: int = 200
#: patch disk as a fraction of the active object extent (spec: 10-15%).
SUPPORT_FRAC: float = 0.125
N_RINGS: int = 3
N_SECTORS: int = 8
#: Item-2 gates.
```

### caller `matching/m70/placemap_v2_precompute.py:32-60` (references `TWO_PI`)

```python
COVERAGE_GATE: float = 0.90
COUNT_VARIATION_MAX: float = 0.20
#: candidates stay inside the perception-derived core (p90 radius x this).
OBJECT_CORE_FRAC: float = 1.15
#: non-redundant sampling: minimum separation between Place anchors, as a
#: fraction of the patch radius.  DETERMINISTIC relaxation ladder: a full pass
#: at the current level that cannot reach the target drops to the next level and
#: re-scans (accepted Places are never evicted), so a packed object still fills
#: the ~100-200 contract without ever merging duplicates at one level.
MIN_SEP_LADDER: Tuple[float, ...] = (0.75, 0.55, 0.40, 0.30)
#: coverage repair uses the ladder's last level.
MIN_SEP_RELAXED_FRAC: float = MIN_SEP_LADDER[-1]

SECTOR_CENTERS: Tuple[float, ...] = tuple(
    (j + 0.5) * TWO_PI / N_SECTORS for j in range(N_SECTORS))       # (j+0.5)*45deg
RING_RADII: Tuple[float, ...] = tuple(
    (i + 0.5) / N_RINGS for i in range(N_RINGS))                    # ring centers, /R

#: aliases of the contract layout -- contracts.READOUT_DIMS is the source of
#: truth (COLOUR includes the circular chroma triplet; SURFACE the two
#: circular fold slots).
BOUNDARY_DIM: int = READOUT_DIMS["BOUNDARY"]                          # 58
COLOUR_DIM: int = READOUT_DIMS["COLOUR"]                              # 61
SURFACE_DIM: int = READOUT_DIMS["SURFACE"]                            # 33
STRUCTURE_DIM: int = READOUT_DIMS["STRUCTURE"]                        # 29

#: [AUDIT 3] scale-proportional smoothing + polarity framing.
#: gaussian sigma for the grey used by gradients/Hessians, as a fraction of
#: the patch support (1/8 -> true contour curvature, not 1-px noise).
```

### caller `matching/m70/placemap_v2_precompute.py:68-96` (references `Place`)

```python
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
#: [v2.2] BOUNDARY oriented-energy histogram: 8 axial (mod pi) bins over
#: the Place support, weighted by gradient magnitude.
ORIENT_BINS: int = 8

#: sig class -> landmark family (uppercased).  Everything else samples.
#: [AUDIT 3] T/Y/L/Arrow/RegionShape are junction/region structure, not
```

### caller `matching/m70/query_weighting.py:211-239` (references `Place`)

```python
        if abs(float(w.mean()) - 1.0) > 1e-9:
            return abstain('veto_budget_infeasible')
    return QueryWeights(dict(zip(CHANNELS, map(float, w))), n, spread, 'ok', False)


# ---------------------------------------------------------------------------
# Build B2: within-view repetition sharing and query-only weighting.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class QuerySelfWeights:
    """Per-query weights computed ONLY from the query view's own evidence.

    No target/gallery view, feature, or label is read by
    :func:`query_self_weights`.  Weights cover features (per-dimension),
    nodes (Place repetition), edges (per-channel query edge support) and
    placement (query figure-weight reliability).
    """
    channel_weights: Mapping
    feature_weights: Mapping
    node_weights: Mapping
    edge_weights: Mapping
    placement_weights: Mapping
    reliability: Mapping
    reason: str = "ok"
    abstained: bool = False
    #: [Build F] per-channel node repetition weights: a readout change in
    #: one channel can only move that channel's node weights, never another.
    node_weights_by_channel: Mapping = field(default_factory=dict)
    schema = "m70-query-self-v1"
```

### caller `matching/m70/query_weighting.py:296-324` (references `descriptor_version_of_readouts`)

```python
    return np.clip(a, lo, hi)


def _repetition_channel(pm, channel, threshold, feature_scale=True):
    """Inverse near-identical density from ONE channel's own readouts only."""
    n = len(pm.places)
    if n <= 1:
        return {p.place_id: 1.0 for p in pm.places}
    if not (0.0 <= float(threshold) <= 1.0):
        raise ValueError("threshold must be in [0, 1]")
    mat = np.asarray([getattr(r, channel.lower()) for r in pm.readouts],
                     dtype=float)
    from matching.m70 import contracts as CT
    if feature_scale:
        version = CT.descriptor_version_of_readouts(pm.readouts)
        mat = mat / np.asarray(CT.readout_scales_for(version)[channel],
                               dtype=float)
    #: [1B.1] repetition distances run over FEATURE dims only:
    #: metadata slots (strength gates, anchor Lab, coarse
    #: duplicates) never enter the density sim.
    if mat.ndim == 2 and mat.shape[1] == int(CT.READOUT_DIMS_V1[channel]):
        mat = mat[:, list(CT.feature_dims(channel))]
    #: [Part 3] v1-only: COLOUR never abstains (the v2 abstained-row
    #: exclusion died with v2), so `abst` is identically all-False and
    #: local_density sees every row.
    abst = np.zeros(n, dtype=bool)
    mat_ok = mat[~abst] if abst.any() else mat
    #: [Part 3] the v2 COLOUR feature_dim_slice (0..5) repetition
    #: path died with v2; v1 repetition distances always used the
```

### caller `matching/m70/query_weighting.py:366-394` (references `Place`)

```python
    by_ch = repetition_weights_by_channel(pm, threshold=threshold,
                                          feature_scale=feature_scale)
    ids = [p.place_id for p in pm.places]
    if not ids:
        return {}
    w = np.mean([np.asarray([by_ch[ch][pid] for pid in ids], dtype=float)
                 for ch in CHANNELS], axis=0)
    return {pid: float(v) for pid, v in zip(ids, w)}


def query_self_weights(pm, geoms=None, *, w_min=0.25, w_max=2.5, eps=1e-12):
    """Compute per-query weights using ONLY the query view's own evidence.

    - features: per-dimension query dispersion reliability (constant dim -> 1)
    - nodes: query repeated-Place sharing (inverse density)
    - edges: per-channel query typed-edge support (more own edges -> more say)
    - placement: query figure_weight reliability
    - channels: combined query readout dispersion reliability

    Target maps/features/labels are never arguments, so target changes cannot
    move these weights.  Small/empty queries abstain to neutral all-ones.
    """
    if not (0 <= w_min <= 1 <= w_max and eps >= 0):
        raise ValueError("invalid query weight bounds")
    n = len(pm.places)
    if n < 4:
        return _neutral_self_weights(pm, "insufficient_query")
    mats = {}
    stds = {}
```

### caller `matching/m70/recognition.py:1-24` (references `COLOUR_CONSTANCY_MODES`)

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
    edge_graph_mode: Literal["all_pairs", "knn", "hybrid"] = "hybrid"
```
