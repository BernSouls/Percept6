"""Runtime defaults for perception, graph binding and structural matching."""
from __future__ import annotations

import math
import os
from typing import Dict, Optional, Tuple


EPSILON = 1e-9

HASH_BITS = 64  # Legacy OPAQUE signature hash width

W_HISTORY = 20  # General history window (legacy)

W_T = 10  # Temporal coherence window for transduction Ch 3

W_R = 20  # Rhythm window (self-binder + Periodicity binder)

W_CM = 10  # Co-motion window (velocity coherence)

W_SEQ = 20  # Sequence window (§2.3, §5.7)

W_SYNC = 20  # Synchrony window (P2-2)

# v30 concept-path thresholds (retained for ConceptGraph's witness path)
THETA_OPP = 3

THETA_CONF_DEFAULT = 3

THETA_CONF_MIN = 2

THETA_CONF_MAX = 10

THETA_ANCHOR_DEFAULT = 2

THETA_SPAN = 2

THETA_WITNESS = 5

THETA_DECISIVE = 0.5

ETA_ARITY = 0.05

RHO_SYM_MAX = 0.5

N_MAX_AMBIGUITY = 50

TAU_AMBIGUITY = 500

TAU_FORGET = 1000

TAU_TOMBSTONE = 1000

N_LN = 8

THETA_LN = 0.6

N_CAND_MAX = 1000

N_LAYER_MAX = 500

N_NODE_MAX = 5000

N_TOMB_MAX = 1000

# v30 §2.1.16: N_protoMax — max sensory-grounding prototypes. Previously
# misnamed N_ANCHOR_MAX ("InnateReflex working-memory cap"), which collided
# semantically with the constitutional anchor bound N_ANCHOR_MAX_3D = 16
# (13_Update §3.4 working-memory bottleneck).
N_PROTO_MAX = 1000

N_ANCHOR_MAX = N_PROTO_MAX  # DEPRECATED alias; prefer N_PROTO_MAX / N_ANCHOR_MAX_3D

PATTERN_NODE_TTL = 100  # §1.11

TARJAN_CADENCE = 1  # [P2-3] §5: recomputes of the articulation-point cache

THETA_ACT_MAX = 0.9

THETA_ACT_FLOOR = 0.05

W_INIT = 0.5

W_MAX = 10.0

BETA_W = 0.99  # Spec: β_edge

ETA_W = 0.1    # Edge-weight delta EMA decay (v30 value; consumed by

DELTA_W = 0.001

KAPPA_COACT = 0.1  # Legacy: edge.CoAct_EMA update rate

BETA_E = 0.998

ETA_E = 5.0

THETA_EDGE_ACTIVE = 0.1  # Initial active-edge threshold, all types

KAPPA_ENTROPY_FEEDBACK = 0.01  # [P2-4] §8: gain on type-dominance term in

# θ_edge ← θ_edge + κ(r̄ - ρ_target) + κ_entropy·max(0, share - 1/|types|).
# Pushes down over-dominant edge types to keep the type-share distribution
# from collapsing (entropy homeostasis).
TAU_EDGE_INACTIVE = 500  # Pruning threshold per edge type

RF_MAX = 10**9

TAU_RECENT = 200

EPS_INITIAL = 0.25

C_ENABLEMENT = 1.0

C_MAX = 10**6

KAPPA_SPEC = 4.0

MOTION_SPEED_MAX = 1.0  # velocity normalization ceiling (V_MAX)

PRESENCE_EMA_BETA = 0.9              # presence EMA decay (all lenses)

ORIENTATION_N_THETA = 24

# Elongation bins over [0, 1].
ORIENTATION_N_ELONG = 5

# Above this elongation (near-circular region), the major axis is
# ill-defined and the lens skips the entity.
ORIENTATION_ELONG_SKIP = 0.9

ORIENTATION_ELONG_ABSENT_EMIT = False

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

OCCLUSION_3D_MIN_DEPTH_DIFF = 0.08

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

ANTIPHASE_ENABLED: bool = False

ANTIPHASE_MIN_CONFIDENCE: float = 0.19

CONTACT_MAX_PER_NODE: int = 2

CONTACT_CAP_ENABLED: bool = False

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
PLACE_LAYER_LENSES: Tuple[str, ...] = ("Orientation", "Texture", "Color",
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

# B.14 recurrent contour grouping (ContourGainState).
CONTOUR_GAIN_INCREMENT: float = 0.1

CONTOUR_GAIN_DECAY: float = 0.9

CONTOUR_GAIN_FLOOR: float = 0.001

MAX_CONTOUR_GAIN_ENTRIES: int = 5000

MAX_CONTOUR_GAIN_VALUE: float = 1.0

RECURRENT_GROUPING_ENABLED: bool = False

RECURRENT_GROUPING_STEPS: int = 4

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

ACTIVATION_EMISSION_ENABLED: bool = False

EDGE_TAXONOMY_V2: bool = False

EDGE_CROSS_SCALE_IDENTITY_ENABLED: bool = False

V2_MAX_CANDIDATES_PER_CATEGORY: Dict[str, int] = {}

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

ETA_SEQ_AGE = 0.1  # §1.12 SEQUENCE age decay

CONTRAST_MIN_OBS = 5  # Min observations for contrast signal

PERSISTENCE_CHANGE_THRESHOLD = 0.1  # "B changes" magnitude threshold

Q_S = 0.1  # Feature-vector stability quantization

Q_T = 1.0  # Time quantization

DEG_MAX_3D = 8  # 3D contact degree maximum

DEG_MAX = 50  # Legacy 2D degree maximum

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

# [Phase 1 Decision 1] ConceptGraph three-signal pruning thresholds.
THETA_A = 0.05

THETA_RF = 0.001

THETA_FERTILE_PROTECT = 0.1 * RF_MAX

THETA_PRUNE_SPECIFICITY = 0.5

# [Phase 1 Decision 1] Per-step eviction cap: prevents mass extinction
# when many dormant concepts cross the three-signal threshold in one step.
MAX_PRUNE_PER_STEP = 10

# Use global-consistency alignment for correspondence in the live MCS path.
# DARK by default (A/B in the Phase 6 protocol): it changes every MCS score, so
# it is built and switchable now and validated before any default flip. The
# mechanism is fully live via matching/fuzzy.py regardless of this flag.
MATCH_GLOBAL_CONSISTENCY_ENABLED = False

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

MATCH_NEIGHBOR_BIN_CREDIT: bool = False

MATCH_POPULATION_EMD: bool = False

EDGE_UNPARAMETERISED_STRUCTURAL_MATCH: bool = True

EDGE_UNMEASURED_IS_NOT_EVIDENCE: bool = True

MATCH_EDGE_MASS_CONTAINMENT: bool = False

MATCH_SKIP_INCOMPARABLE_RELATIONS: bool = False

MATCH_KEEP_HIERARCHY_MEMBERS: bool = False

MATCH_TEMPLATE_MEDIAN_EXEMPLAR: bool = False

MATCH_CONSENSUS_COUNT_ABSTENTIONS: bool = False

EDGE_LOOKUP_KEY_IS_NOT_A_MEASURED_AXIS: bool = False

EDGE_SPECIFICITY_CAP_SAME_SCHEMA: bool = False

GAMMA_CF = 0.99  # Counterfactual decay per step

RHO_SMOOTH = 0.9  # EMA for smoothed causal probabilities

N_CF_MIN = 5.0

C_HYST_NECESSITY = 0.5

EPS_HYST_NEC_MIN = 0.02

BFS_MAX = 10          # v30 §2.1.7 BFS_max

D_MAX = 10

# [PHASE F] The Size lens is PURGED: on a uniform patch grid every region
# has identical radial extent, so the lens emitted one constant bin per
# patch (a tautology) and polluted the Part signature. The lens body is
# retained in lenses.py but run_all only calls it when this flag is set.
SIZE_LENS_ENABLED: bool = False

TAU_REVERT = 3                # τ_revert recognition failure streak threshold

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

FIELD_BORDER_DISCARD_PER_CHANNEL = False

BINDER_COMPLETE_POSITION_MAP = True

GRAPH_STAGE6_RELATIONS = False

GRAPH_CONTOUR_SUCCESSOR = True

CONTOUR_LANDMARK_KNN_K = 4

MATERIAL_CLIQUE_KNN_K: int = int(os.environ.get("MATERIAL_CLIQUE_KNN_K", "6"))

#: [M61 / STEP 4a] the MATERIAL DIVERGENCE FLOOR: a boundary between two regions that measure the
#: SAME material is not a boundary.  The emitter already computes the mean divergence
#: (`mat`, 0..1); this floor requires it to be at least this before an edge is emitted at all.
#: 0.0 is OFF (every pair survives), so the flag ships inert.
MATERIAL_DIVERGENCE_FLOOR: float = float(os.environ.get("MATERIAL_DIVERGENCE_FLOOR", "0.0"))

ATTACHMENT_EVERY_NAMED_HOST = True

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

CHROMATIC_OPPONENT_COLOR_CONSTANCY: bool = False

CHROMATIC_COMBINED_SIMPLE_RETAINED: bool = False

CHROMATIC_WINNER_SYMMETRIC: bool = False

TEXTURE_BOUNDARY_GABOR: bool = True

PLACEMENT_ILLUMINANT_LINEAR: bool = os.environ.get("PLACEMENT_ILLUMINANT_LINEAR", "1") not in ("0", "false", "")

ORIENTATION_N_CONTRAST = 16

ORIENTATION_MIN_RESPONSE = 0.02

SIMPLE_CELL_GAIN = 0.8

SIMPLE_PHASE_SNR_MIN = 0.4

SIMPLE_SNR_FLOOR = 0.1

# [B.30 Tier-1 Fix A / B.15] |normalized signed phase-0 response|
# above this classifies the anchor as ON- or OFF-dominant; below, as
# balanced. Consumed by polarity_lens.PolarityLens._anchor_polarity.
POLARITY_ON_THRESHOLD = 0.35

POLARITY_RICH_FIELD_UNIFIED: bool = False

# [B.46] Retinal ON/OFF front end (draft: retinal_frontend.py).
# Difference-of-Gaussians center/surround, then half-wave rectified
# into the ON and OFF channels the Gabor bank runs on separately.
RETINAL_CENTER_SIGMA = 1.0

RETINAL_SURROUND_MULT = 3.0

# [B.48] Dimension-specific feature attention (Reynolds & Heeger 2009).
ATTENTION_BETA_FEAT = 0.4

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

AF_CHANNEL_GAP_RAD = math.pi / GABOR_N_THETA

AF_MAX_DELTA_THETA = AF_CHANNEL_GAP_RAD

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

JUNCTION_MAX_GAP = 3.0

COCIRCULAR_MAX_PATH_ANGLE: float = math.pi / 6.0

# [STAGE 7 / PHASE 7] `lenses/v2.py` reads JUNCTION_ARM_CLUSTER_TOL with a
# fallback of pi/36 and NO declaration anywhere: the knob existed only in the
# call site.  Declared at the value the fallback already supplied.
JUNCTION_ARM_CLUSTER_TOL: float = math.pi / 36.0

SETTLE_MAX_ITERS = 6

SETTLE_STABILITY_EPS = 0.02

SETTLE_TOP_K = 3

HYPOTHESIS_MAX_BOXES = 8

HYPOTHESIS_MATCH_MIN = 0.75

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

MOTION_DIRECTION_BINS: int = 8

MOTION_COHERENCE_BINS: int = 8

MOTION_SPEED_BINS: int = 8

MOTION_TRANSPARENCY_BINS: int = 8

MOTION_C50: float = 0.5

MOTION_RF_SIGMA_PX: float = 3.0

BINOCULAR_DISPARITY_FROM_Z: bool = False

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

#: [M57 / 3] The soft L3/L4 gate's reach, in front-end pixels: the same 24 px the deleted
#: lattice's "1.5 strides" came to at the 256 reference, now a length on the object.
FE_SOFT_GATE_REACH_PX: float = 24.0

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

#: [L3] Content-token spine (mutual-best successor/predecessor + chain families).
FE_L3_SPINE: bool = False

#: [L4] Content-token junctions (vertices and occlusion T-points).
FE_L4_JUNCTIONS: bool = False

#: [L4] Corner turn threshold (degrees) for a CONTOUR_PEAK to count as a
#: vertex: the chain tangent must turn this far against a chain-neighbour.
#: Pre-registered from the tracer calibration (consecutive-peak angle q0.90).
L4_CORNER_TURN_DEG: float = 45.0

FE_SUBPIXEL_PEAK_POS: bool = False

#: [L4] Corner de-duplication radius (px): two detected corners closer than
#: this are one vertex (a box corner often carries two nearby turning peaks).
L4_CORNER_DEDUP_PX: float = 8.0

#: [L6] Weisfeiler-Lehman structural address (k=1,2,3) on kept relation families.
FE_L6_ADDRESS: bool = False

#: [1a] Soft binder channel gate: replace the norm_sig >= threshold pass/fail
#: with a weight in [0,1] rising smoothly across a band around the threshold.
#: [FINAL CHECK G] turned ON by default: B (edge stability) passes (both
#: families KEPT, preservation ~0.88, beats_null).
FE_SOFT_CHANNEL_GATE: bool = True

#: [1b] Soft L3/L4 gates: every hard cut (reach, mutual-best, corner turn,
#: T-point gap, dedup radius) becomes a graded weight; dedup merges by max
#: weight instead of deleting.
#: [FINAL CHECK G] turned ON by default: B passes.
FE_SOFT_L3_L4_GATE: bool = True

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

#: [2] Enable the vector structural address (the old hash stays as canonical
#: ID only).  OFF until PART B wires it to the matcher (B2): the address is a
#: fast code of node similarity used ONLY to seed the matcher.  [Task 3 A1]
FE_VECTOR_ADDRESS: bool = False

#: [2] Dimension of each symbol's fixed random vector.
VECTOR_ADDRESS_DIM: int = 1024

#: [2] Fixed self_weight on a node's own address term (stops a weak edge from
#: being normalized up to full strength).
VECTOR_ADDRESS_SELF_WEIGHT: float = 1.0

#: [2] Number of WL levels kept (1..3), mirroring the existing L6 flag.
VECTOR_ADDRESS_MAX_K: int = 3

BOUNDARY_COMPLEXITY_PARTICIPATION: bool = False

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

PLACEMENT_GRADED_POPULATIONS: bool = os.environ.get(
    "PLACEMENT_GRADED_POPULATIONS", "1") != "0"

KP_POPULATION_PAYLOAD_STRICT: bool = os.environ.get(
    "KP_POPULATION_PAYLOAD_STRICT", "0") != "0"

BOUNDARY_CIRCULARITY_RADIAL: bool = os.environ.get(
    "BOUNDARY_CIRCULARITY_RADIAL", "1") != "0"

RICH_REGULARITY_CORRELATION: bool = os.environ.get(
    "RICH_REGULARITY_CORRELATION", "0") != "0"

RICH_TEXTURE_ABSENT: bool = os.environ.get("RICH_TEXTURE_ABSENT", "0") != "0"

RICH_ROUGHNESS_FULL_SCALE: bool = os.environ.get(
    "RICH_ROUGHNESS_FULL_SCALE", "0") != "0"

KP_ANISOTROPY_RATIO: bool = os.environ.get("KP_ANISOTROPY_RATIO", "1") != "0"

KP_NOISE_FLOOR_K: float = float(os.environ.get("KP_NOISE_FLOOR_K", "6.0"))

INTERIOR_EDGE_ABS_MIN: float = float(os.environ.get("INTERIOR_EDGE_ABS_MIN", "%.10f" % (0.5 / 255.0)))

INTERIOR_CHROMA_BARRIER: bool = os.environ.get("INTERIOR_CHROMA_BARRIER", "1") != "0"

LENS_AREA_FROM_SHAPE: bool = os.environ.get("LENS_AREA_FROM_SHAPE", "1") != "0"

LENS_ANCHOR_RESOLUTION: bool = os.environ.get("LENS_ANCHOR_RESOLUTION", "1") != "0"

FE_L6_SIGMA_CONTENT: bool = os.environ.get("FE_L6_SIGMA_CONTENT", "0") != "0"

FE_CONTENT_PLACES: bool = os.environ.get("FE_CONTENT_PLACES", "0") != "0"
