"""parameters/_text.py -- the canonical parameter text (Move 7b).

Byte-for-byte the former parameters.py. Executed exactly once, in the
original statement order, so every intra-file dependency
(e.g. THETA_FERTILE_PROTECT = 0.1 * RF_MAX) resolves as it did before
the split. Nothing else in this package re-defines a constant; the
view modules only re-export names from here.
"""
from __future__ import annotations

"""
parameters.py — Canonical Architecture Configuration
Single source of truth for constitutional constants and homeostatic baselines.

Organization (v31):
  1.  Numerical safety
  2.  Hash widths
  3.  Time & history windows
  4.  Crystallization & witness thresholds
  5.  Capacity limits
  6.  Activation & adaptation
  7.  Edge weights (shared EMA parameters)
  8.  Edge homeostasis & per-type thresholds
  9.  Fertility & growth potential
  10. Credit & step-blame
  11. Contextual fertility
  12. Extraction: lenses
  13. Extraction: binders (order-1)
  14. Extraction: binders (order-2)
  15. Extraction: self-binders
  16. Extraction: quantization
  17. Binder threshold mechanism
  18. Builder (§4.22)
  19. Consolidator (§5.13)
  20. Mapper (§6.8)
  21. Executor (§7.8)
  22. Prediction (§8.8)
  23. Utility engine
  24. Satiety & lockouts
  25. Edge type classification
  26. Legacy (v30 constants retained during migration)

Naming convention: constants use SPEC NAMES where the spec provides one.
Greek letters map to English names (τ→TAU, θ→THETA, κ→KAPPA, ε→EPS, λ→LAMBDA,
η→ETA, α→ALPHA, β→BETA, γ→GAMMA). Module prefixes are NOT added; if a
spec name is unique across all sections, it is used bare. Collisions are
handled by section context or explicit disambiguating suffixes.
"""

import math

# [GAS LINE] Toggle for discriminative-mass weighting in query scoring.
# When False, evidence_score sees uniform mass and behaves exactly as before
# this feature existed. Kill switch, not a tuning parameter.
EVIDENCE_DISCRIMINATIVE_MASS: bool = True
import os
from typing import Dict, Optional, Tuple

# =============================================================================
# 1. NUMERICAL SAFETY
# =============================================================================

EPSILON = 1e-9

# =============================================================================
# 2. HASH WIDTHS
# =============================================================================

HASH_BITS = 64  # Legacy OPAQUE signature hash width
HASH_BITS_CANONICAL = 128  # v31 canonical subgraph hash width (§4.12)

# =============================================================================
# 3. TIME & HISTORY WINDOWS
# =============================================================================

W_HISTORY = 20  # General history window (legacy)
W_T = 10  # Temporal coherence window for transduction Ch 3
W_R = 20  # Rhythm window (self-binder + Periodicity binder)
W_CM = 10  # Co-motion window (velocity coherence)
W_SEQ = 20  # Sequence window (§2.3, §5.7)
W_SYNC = 20  # Synchrony window (P2-2)
W_CONFIRM = 5  # Effect-detection window (causal attribution, §8.8)
W_CHUNK = 20  # CHUNK co-activation window
W_PLAN_CHUNK = 100  # Legacy: plan-reuse window for CHUNK

# =============================================================================
# 4. CRYSTALLIZATION & WITNESS THRESHOLDS
# =============================================================================

# v30 concept-path thresholds (retained for ConceptGraph's witness path)
THETA_OPP = 3
THETA_CONF_DEFAULT = 3
THETA_CONF_MIN = 2
THETA_CONF_MAX = 10
THETA_ANCHOR_DEFAULT = 2
THETA_ANCHOR_CAUSAL = 1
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

# v31 subgraph-path thresholds (§4.17)
THETA_OPP_SUBGRAPH = 3
THETA_CONF_SUBGRAPH = 3
THETA_SPAN_SUBGRAPH = 2
THETA_ANCHOR_SUBGRAPH_SINGLE = 1  # SPATIAL_OBJECT, EVENT_CAUSAL, TEMPORAL_CHAIN
THETA_ANCHOR_SUBGRAPH_DEFAULT = 2  # All other families

# =============================================================================
# 5. CAPACITY LIMITS
# =============================================================================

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
N_ANCHOR_MAX_3D = 16  # 13_Update §3.4: constitutional working-memory bound
N_CTX_MAX = 50  # Per-concept context cap (FertilityEngine)
N_EDGE_MAX = 100000  # v30 §2.1.6: max tracked (state, action) pairs (AEM)

# v31 §2.8.1: max valid operator-instances considered per promoted operator
# (before the family-key/anchor filter prunes to valid_instances).
OPERATOR_MAX_INSTANCES: int = 100

# v31 Builder/Consolidator/Mapper capacity bounds
BUILDER_CANDIDATE_MAX = 50  # §4.12 max nodes in a CandidateSubgraph
CORE_SIZE_CAP_NODES = 20  # §4.12, §5.13
CORE_SIZE_CAP_EDGES = 40  # §4.12, §5.13
FRONTIER_MAX = 10_000  # §4.11.1
TRANSPOSITION_TABLE_MAX = 1_000_000  # §4.11.1
MAX_ANCHORS_PER_CANDIDATE = 32  # §4.3.1
MAX_SITUATION_SIZE = 50  # §6.2
MAX_MCS_CANDIDATES = 100  # §5.7
MAX_PENDING = 1000  # §8.5.1
MAX_SURPRISE_QUEUE = 100  # §4.10.5, §8.6.4
MAX_SURPRISE_PER_STEP = 10  # §8.6.4
N_REDUCTION_TEMPLATES = 50  # §5.4
PATTERN_NODE_TTL = 100  # §1.11
TARJAN_CADENCE = 1  # [P2-3] §5: recomputes of the articulation-point cache
# in _prune_pattern_nodes happen at most once every TARJAN_CADENCE steps.
# 1 = recompute every pruning pass (exact, no staleness); raise only if
# Tarjan cost dominates step time on large structure graphs.
N_PROTO_MAX_EBAF = 200  # §8.4.1
# NOTE (§4.17): candidate `contexts` is unbounded in v31. No cap constant
# exists; if memory pressure becomes real, add a deterministic hash-order
# eviction policy and introduce MAX_CONTEXTS_PER_CANDIDATE at that time.

# =============================================================================
# 6. ACTIVATION & ADAPTATION
# =============================================================================

THETA_ACT_MIN = 0.1
THETA_ACT_MAX = 0.9
THETA_ACT_FLOOR = 0.05
KAPPA_ACT = 0.04
RHO_ACT_TARGET = 0.2
KAPPA_SUPPORT = 1.0
ETA_SUPPORT = 0.05
BETA_SUPPORT = 0.8
S_MAX = 100.0
SIGMA_ACT_NOISE = 0.05
DELTA_ACT = 0.02
ADAPT_RATE = 0.02
# v30 §2.18.2 architectural guarantee: adapt_cap MUST satisfy
#     adapt_cap > 1.0 − θ_act_floor
# so sustained activation at z = 1.0 eventually deactivates and re-onsets.
# The v30 table default (0.7) violates its own MUST at θ_act_floor = 0.05;
# the normative constraint governs over the stale default. Derived from
# constitutional constants (one hysteresis margin δ_act above the bound):
ADAPT_CAP = 1.0 - THETA_ACT_FLOOR + DELTA_ACT  # = 0.97 > 0.95 ✓
ADAPT_DECAY = 0.8

# =============================================================================
# 7. EDGE WEIGHTS (shared EMA parameters)
# =============================================================================
# §1.12: all edge types share the same EMA update formula:
#   weight = BETA_W * weight + (1 - BETA_W) * signal
# β_edge in the spec corresponds to BETA_W here.
# W_INIT and W_MAX apply to all edge types uniformly in v31.

W_INIT = 0.5
W_MAX = 10.0
BETA_W = 0.99  # Spec: β_edge
ETA_W = 0.1    # Edge-weight delta EMA decay (v30 value; consumed by
               # concept_graph's per-concept params and edge homeostasis)
DELTA_W = 0.001
KAPPA_COACT = 0.1  # Legacy: edge.CoAct_EMA update rate

# --- Hebbian edge reinforcement (structural_evidence boost) ---
# β_e: per-step decay of the per-edge crystallization-evidence EMA.
#   0.998^500 ≈ 0.367, so an edge idle for TAU_EDGE_INACTIVE = 500 steps
#   has its evidence decayed to ~0.37 — clearly on its way to zero
#   without having fully forgotten recent usefulness. Half-life ≈ 346.
# η_e: boost magnitude at evidence saturation. An edge with e → 1.0 has
#   its firing signal multiplied by (1 + η_e). 5.0 → 6× boost at
#   saturation. Raised from 0.5 after Part 1b canary showed zero pin
#   movement — the observed evidence distribution (mean 1e-5 to 2e-3)
#   is three orders of magnitude below the range that η_e = 0.5 was
#   designed for. At η_e = 5.0, tool edges near the mean get a ~1%
#   boost and high-evidence edges get ~25%, which is a magnitude that
#   can plausibly affect activation spreading and situation retrieval.
#   If pins move by more than ~50, this is the first knob to lower.
BETA_E = 0.998
ETA_E = 5.0

# =============================================================================
# 8. EDGE HOMEOSTASIS & PER-TYPE THRESHOLDS
# =============================================================================
# §1.12 per-type thresholds and homeostatic targets. v31 initializes all
# types to the same values; type-specific tuning is v32.

THETA_EDGE_ACTIVE = 0.1  # Initial active-edge threshold, all types
RHO_EDGE_TARGET = 0.3  # §1.12 initial homeostatic target
KAPPA_EDGE_HOMEOSTASIS = 0.05  # κ in θ_edge ← θ_edge + κ(r̄ - ρ_target)
KAPPA_ENTROPY_FEEDBACK = 0.01  # [P2-4] §8: gain on type-dominance term in
# θ_edge ← θ_edge + κ(r̄ - ρ_target) + κ_entropy·max(0, share - 1/|types|).
# Pushes down over-dominant edge types to keep the type-share distribution
# from collapsing (entropy homeostasis).
TAU_EDGE_INACTIVE = 500  # Pruning threshold per edge type

# =============================================================================
# 9. FERTILITY & GROWTH POTENTIAL
# =============================================================================

RF_MAX = 10**9
ALPHA_GP = 0.3
BETA_GP = 0.6
GAMMA_GP = 0.1
DELTA_GP = 0.2
GP_MAX = 1.0 + ALPHA_GP + BETA_GP + GAMMA_GP + DELTA_GP
TAU_RECENT = 200

# =============================================================================
# 10. CREDIT & STEP-BLAME
# =============================================================================

EPS_INITIAL = 0.25
C_ENABLEMENT = 1.0
C_PLAN = 0.1
C_SUBGOAL = 0.05
C_MAX = 10**6
KAPPA_SPEC = 4.0
RHO_REVERSAL = 0.5
N_STEP_MIN = 5

# =============================================================================
# 11. CONTEXTUAL FERTILITY
# =============================================================================

ETA_CTX = 0.3  # §8.8 (v31 value; v30 was 0.5)
BETA_CTX = 0.995  # §8.12 per-step CF decay
K_CONTEXT = 10
CF_MAX = RF_MAX
C_CTX = C_ENABLEMENT
THETA_PROTO_EF = 0.2  # §8.4.2 prototype registration threshold
TAU_PROTO_DECAY = 1000  # §8.4.3 prototype decay timescale
ETA_EBAF = 0.2  # §8.8 η_ebaf (v30 had 0.3)

# =============================================================================
# 12. EXTRACTION: LENSES
# =============================================================================
# §2.2. Constants for lens emission, normalization, and signal construction.

BOUNDARY_LENS_RADIUS_MULT = 1  # radius = R_BOUNDARY * 2^scale_idx
COLOR_QUANT_BINS = 12  # 12 bins per RGB channel
MOTION_SPEED_MAX = 1.0  # velocity normalization ceiling (V_MAX)
MOTION_DIR_BINS = 8  # direction quantization bins per axis
POSITION_NORM_RANGE = 1.0  # egocentric position normalization range.
                                     # Set to the expected maximum displacement of
                                     # entities from the agent. Tabletop (m): 1.0
                                     # is correct. Larger environments must raise
                                     # this to avoid clamping-induced information loss.
ONSET_AGE_NORM = 100.0  # age normalization window
# SIZE_RADIUS_MIN / SIZE_RADIUS_MAX are derived from the adapter's physical
# radii in Section 28 (single definition; r_min / R_max_obj per 13_Update).
TEXTURE_DEPTH_VAR_MAX = 1.0  # local depth-variance ceiling
TEXTURE_DELTA_EMA_BETA = 0.9         # planarity-delta EMA decay (Texture lens)
PRESENCE_EMA_BETA = 0.9              # presence EMA decay (all lenses)

# --- Orientation lens (v8) ---
# Angle bins over [0, π). N_theta = 24 → 7.5° resolution. Slot 0 of the
# ORIENTATION signature is circular (see CIRCULAR_CYCLE_LENGTHS in
# primitives). NOTE: primitives.CIRCULAR_CYCLE_LENGTHS["ORIENTATION"][0]
# and the ORIENTATION range in CONSTITUTIONAL_RANGES must stay in sync
# with this value; both are hard-coded there for layering reasons.
ORIENTATION_N_THETA = 24
# Elongation bins over [0, 1].
ORIENTATION_N_ELONG = 5
# Above this elongation (near-circular region), the major axis is
# ill-defined and the lens skips the entity.
ORIENTATION_ELONG_SKIP = 0.9
# [M63 / D14 ARM] When elongation is NOT MEASURED (obs.get_elongation returns
# None), the Orientation lens currently `continue`s, dropping the entire peak
# (both complex and simple emissions). That veto starves hypercolumn regions
# whose elongation is absent. This flag, OFF by default (bit-identical), when
# ON emits the peak with an ABSENT elongation slot instead of dropping it --
# the null reader skips ABSENT slots, so the unmeasured axis contributes no
# fabricated agreement. Pre-registered representation arm.
ORIENTATION_ELONG_ABSENT_EMIT = False
# Minimum patch gradient energy (region "roughness") for the Orientation
# lens to emit at all. On a uniform patch grid, isotropic/flat patches
# pass the ORIENTATION_ELONG_SKIP gate (elongation ~= 0 < 0.9) and emit an
# essentially arbitrary major axis, seeding a noise lattice that
# ORIENTATION_BEND/JUNCTION weld into one giant component. Measured on the
# apple/car/cow 8x8 patch grid: 80%+ of emitters sit below roughness 0.05
# (flat background) sit below 0.05; smooth-object edges live in the
# 0.035-0.06 band (apple edge max is only 0.064 on 32px patches). 0.05 severed
# that band and killed CONTINUITY on apple/cow (Part=0); 0.035 keeps the
# soft-edge band while still pruning the flat floor (median roughness ~= 0.030).
ORIENTATION_GRADIENT_MIN = 0.035

# --- Orientation segment lens (v9) ---
ORIENTATION_SEGMENT_TARGET_N = 6
ORIENTATION_SEGMENT_MIN_ARC = 4.0
ORIENTATION_SEGMENT_MAX_PER_REGION = 8
ORIENTATION_SEGMENT_N_ARC = 8
ORIENTATION_SEGMENT_ARC_MAX = 32.0
ORIENTATION_SEGMENT_N_POS = 8
ORIENTATION_SEGMENT_MIN_POLYLINE = 12

# --- Contour chaining (v9, removed in v10; dormant) ---
CHAIN_MAX_GAP = 8.0
CHAIN_MAX_ANGLE_DEV = 0.4
CHAIN_MIN_POLYLINE = 8

# --- T-junction detection (v9) ---
T_JUNCTION_MAX_GAP = 6.0
T_JUNCTION_MAX_PERP_DEV = 0.5
T_JUNCTION_MIN_FOREIGN_ARC = 10.0

# --- CURVATURE binder (v9) ---
CURVATURE_SIGMA_THETA = 0.3
CURVATURE_MIN_DELTA_THETA = 0.05

# --- OCCLUSION binder (v9) ---
OCCLUSION_MIN_CONFIDENCE = 0.4
OCCLUSION_3D_MIN_DEPTH_DIFF = 0.08
OCCLUSION_3D_SIGMA_DEPTH = 0.20
# --- Stage 3: 2.5D Ordinal Depth DAG + V4 Polar Fragments ---
# All unmeasured priors, not tuned (futurework6.md §Stage 3).
# Per-source trust applied to depth-constraint effective weights before cycle
# invalidation; T-junctions are trusted above border-ownership votes.
DEPTH_SOURCE_TRUST = {"tjunction": 1.0, "border_ownership": 0.5}
# Minimum |mean signed border-ownership| before a figure/ground ordinal
# constraint is emitted (below this the vote is noise).
# [ROUND 10 / C5] Audited against the v2 field (diagnostics/_field_calibration.py):
# the compared quantity is the mean signed border-ownership VOTE m in [-1, 1],
# not an integration/driving value, so the v2 field formula does not move its
# units. Rule: emit an ordinal constraint only when |m| >= this, i.e. when the
# mean vote is a clear side rather than noise around zero.
DEPTH_BO_MIN_STRENGTH = 0.15
# Pasupathy & Connor object-centred polar fragments: target arc length as a
# fraction of the object envelope radius, and the Menger-curvature clamp.
CONTOUR_FRAGMENT_LEN_FRAC = 0.35
CONTOUR_FRAGMENT_KAPPA_CAP = 8.0

# =============================================================================
# STAGE 4: ARTMAP VIGILANCE & SHOCK SKELETON PARAMETERS
# =============================================================================
# Set to None to keep behavior byte-identical to pre-Stage 4.
# When set to a float in (0, 1], enables ARTMAP prototype resonance merging.
ART_VIGILANCE: Optional[float] = None
ART_MAX_CANDIDATES: int = 64

# Shock graph extraction parameters
SHOCK_STEP_FRAC: float = 0.03
SHOCK_R_MIN_FRAC: float = 0.03
SHOCK_R_MAX_FRAC: float = 1.05
SHOCK_TOL_SYM: float = math.pi / 12.0
SHOCK_TOL_TAPER: float = math.pi / 6.0
SHOCK_MIN_RUN: int = 4
SHOCK_PRUNE_ASPECT: float = 0.5
SHOCK_JOIN_FRAC: float = 1.2

# =============================================================================
# STAGE 5: ASPECT GRAPH & MULTI-VIEW TRANSFORMATION CONSTANTS
# =============================================================================
# [Stage 5 activation] ON. The descriptor source was rewired from dead shock
# ribbons to the live field's PEAK_CHAINs (memory/aspects.py
# build_view_descriptor_from_chains), so a view is now always constructible
# on the region path. Prototypes are viewpoint-windowed by
# ASPECT_ASSIGN_MAX_DEG and links connect DIFFERENT prototypes, so the graph
# is a manifold of per-viewpoint templates joined by experienced
# transformations -- not one averaged blob.
ASPECT_ENABLED: bool = True
ASPECT_PAIR_MODE: str = "metadata"       # "metadata" | "temporal"
ASPECT_VIGILANCE: float = 0.80
# [O7] THE MEMORY CAPS.
#   ASPECT_MAX_VIEWS       The view store's horizon.  It was UNBOUNDED:
#                          every view ever observed was retained in full
#                          (parts, surface, gist, peak map), so the
#                          system's largest memory sink grew without
#                          limit.  The horizon evicts the OLDEST views and
#                          protects a RARE prototype (one with a single
#                          member), because losing its member loses the
#                          prototype.
#   CORE_LIBRARY_MAX_ENTRIES The core library's capacity.  It had no cap:
#                          a core that was never queried accumulated
#                          forever and kept occupying the
#                          MAX_MCS_CANDIDATES ranking pool.  The valve
#                          evicts by recency and fertility and protects
#                          the rare classes.
#   CANDIDATE_CONTEXTS_MAX  A candidate's context set.  It was
#                          UNBOUNDED; the cap keeps the deterministically
#                          smallest context hashes (a hash order, so the
#                          policy does not depend on arrival time).
ASPECT_MAX_VIEWS: int = 4096
CORE_LIBRARY_MAX_ENTRIES: int = 512
CANDIDATE_CONTEXTS_MAX: int = 64
# [O5d] The prototype's RELIABILITY rate: how fast a prototype's
# reliability tracks the evidence of its latest recall.  The reliability
# is an EMA of (score - variability), so a prototype whose members
# disagree is less reliable than one whose members agree at the same
# mean.  0.2 = the reliability moves a fifth of the way to the evidence
# per recall.
ASPECT_PROTO_RELIABILITY_KAPPA: float = 0.2
ASPECT_ASSIGN_MAX_DEG: float = 25.0
ASPECT_LINK_MAX_DEG: float = 50.0
ASPECT_LINK_SIGMA_DEG: float = 30.0
ASPECT_TRACE_ETA: float = 0.2
ASPECT_W_MAX: float = 1.0
ASPECT_TRACE_DECAY: float = 0.998
ASPECT_LINK_MIN_W: float = 0.05
ASPECT_SIGMA_POS: float = 0.35             # in units of R_env
ASPECT_MATCH_MIN: float = 0.35
ASPECT_ORDER_MISMATCH: float = 0.5         # part similarity multiplier when shock order differs
ASPECT_PERSIST_CAP: int = 64
# [Q2] Graded part matching, SHIPPED DARK (off) per the operating policy
# (P1: a scoring-facing change is not enabled until second instances per
# class confirm it). When on, part similarity uses ASPECT_PART_SLOTS and the
# graded slot distance replaces the exact slot-0 equality gate.
# Slot choice is not a free parameter: it is the measured noise screen on
# TRAINING views (diagnostics/_q2_slots.py). A slot is dropped when a single
# value covers >= 75% of all parts (noise-dominated, no spread to match on):
#   slot 0 n_peaks_bin      top-1 share 0.313  F=0.34  -> kept
#   slot 1 mean_theta_bin   top-1 share 0.151  F=2.35  -> kept (strongest)
#   slot 2 theta_var_bin    top-1 share 0.764            -> dropped
#   slot 3 closure_bin      top-1 share 0.986            -> dropped
#   slot 4 curv_summary_bin top-1 share 0.973            -> dropped
#   slot 5 length_bin       top-1 share 0.322  F=0.67  -> kept
ASPECT_GRADED_PARTS: bool = False
ASPECT_PART_SLOTS: Tuple[int, ...] = (0, 1, 5)
# [SIZE SLOT] The view's absolute size (object RMS spread, pixels) is stored as
# its OWN slot (ViewRecord.size) apart from the normalized shape. The matcher
# reads it through a separate log-ratio kernel with this sigma (in log units:
# 0.7 ~= a factor-e mismatch). Enabled by default -- the slot exists precisely
# so size is available to matching; set False to score on normalized shape only.
ASPECT_SIZE_SLOT_ENABLED: bool = True
ASPECT_SIZE_SIGMA: float = 0.7

# =============================================================================
# [W2 / O7] POPULATION-CODED VIEW DESCRIPTOR V2
# =============================================================================
# PROVENANCE (written BEFORE the look-#2 graded number; never tuned after it):
# these are mechanism-derived, not fit to accuracy.
#   * The fragment slots ARE the PEAK_CHAIN population already carried on the
#     detection (POPULATION_AXES["PEAK_CHAIN"]: theta_dist circular 12,
#     curvature 8, length 8). Matching reads the graded overlap
#     (core.population.population_similarity); bins stay the lookup index and
#     enter only as a small coarse term.
#   * The arrangement is object-centred and UPRIGHT: r = |pos| in RMS-spread
#     units, theta = atan2(x, -y) measured from image-up. The position kernel
#     is split into a radial Gaussian (sigma 0.45 RMS) and a circular angular
#     Gaussian (sigma 45 deg), so a part contributes a graded soft address
#     rather than a hard bin.
#   * Surface slots are sampled with the soft interior field as the WEIGHT
#     (perception/interior_field.interior_weighted_sample), never a mask:
#     "interior" weights = interior, "flank" weights = 1 - interior, so the
#     two sides of each contour fragment are represented separately.
#   * Group weights sum to 1 and are declared here. They are the same for
#     every class and every arm; the ablations drop a whole group and
#     renormalise, they do not retune a weight.
# The switch ships DARK: the legacy matcher remains the scorer of record until
# the O9 parity gate is decided.
# [REPRESENTATION MISSION] The graded (population-coded) descriptor is the
# LIVE one: ON. The flag was dark, so the live descriptor carried no surface
# group and no global layout, and the live readout scored a descriptor the
# measured system never produced. It was RENAMED from ASPECT_V2_ENABLED
# because it now selects the V3 descriptor (gist + surface + arrangement +
# shape + populations), not the V2 one. Provenance: rule = "the system
# recognises through what it measures"; date 2026-10-20; mechanism version
# descriptor-v4.
ASPECT_V3_ENABLED: bool = True
ASPECT_V2_W_SHAPE: float = 0.45
ASPECT_V2_W_POS: float = 0.30
ASPECT_V2_W_SURFACE: float = 0.25
# [V3] The CALIBRATED fusion weights (label-free).
#
# Each group is weighted by the product of two MEASURED, LABEL-FREE
# quantities, both computed by diagnostics/_calibrate.py on the dev split:
#   reliability    -- the group's mean similarity between an image and its
#                     OWN perturbed version (shift, scale, gain, blur, noise);
#   distinctiveness-- 1 - (the mean off-diagonal similarity) / (the mean
#                     diagonal similarity) over the dev corpus: how far the
#                     group separates different images.
# The weight is reliability x distinctiveness, normalised over the groups
# that are present. NO LABEL is used in the derivation, so no label can leak
# into the representation. A label-based calibration is reported separately
# as a DIAGNOSTIC UPPER BOUND only.
# Provenance: rule = "a noisy group must not dilute an informative one";
# data source = the ETH-80 dev split (6 instances per class, 3 views);
# date 2026-10-20; mechanism version descriptor-v3.
# The VALUES below are the calibration's output (diagnostics/_calibrate.py,
# manifest diagnostics/_calibration_manifest.json). Reliability is the mean
# self-similarity under shift / scale / gain / blur / noise; distinctiveness
# is the LABEL-FREE nearest-neighbour margin (how far the best other item
# beats the mean of the rest), normalised by the group's similarity range;
# the weight is their product, normalised:
#   shape       reliability 0.7538  distinctiveness 0.1703  -> 0.1939
#   arrangement reliability 0.7565  distinctiveness 0.1792  -> 0.2048
#   surface     reliability 0.9039  distinctiveness 0.1574  -> 0.2149
#   layout      reliability 0.7856  distinctiveness 0.3256  -> 0.3863
# The layout group has the largest margin (it separates the most), so it
# leads; the surface group is the most reliable; the shape group is stable
# but uninformative, so it is quiet.
# (These are the values measured WITHOUT the orientation-anisotropy term in
# the layout's similarity: with that term the layout alone rose but the
# fused arm fell, so the term was dropped and the calibration re-measured
# for the configuration that ships.)
# [RETIRED] The chain-based shape group is retired from the fusion (weight
# 0): a chain's members change with the view, so the group diluted the
# informative ones. Its measurement is still stored on the descriptor (the
# chain's graded population), and the PEAK-FRAGMENT group -- the same
# measurement rebuilt on the peaks, which recur across views -- replaced it.
ASPECT_V3_W_SHAPE: float = 0.0
ASPECT_V3_W_ARRANGEMENT: float = 0.1544
ASPECT_V3_W_SURFACE: float = 0.2295
ASPECT_V3_W_LAYOUT: float = 0.3489
# The SIZE group: the object's absolute extent (its own kernel, the
# RMS-normalised spread is NOT reused -- the normalised shape is the other
# groups' business). Its weight is calibrated with the others; the size is
# the most SCALE-sensitive group, so the calibration gives it the smallest
# share if it deserves one.
#
# The calibration's output (diagnostics/_calibrate.py, manifest
# diagnostics/_calibration_manifest.json): reliability is the mean
# self-similarity under shift / scale / gain / blur / noise, distinctiveness
# is the LABEL-FREE nearest-neighbour margin, and the weight is their
# product, normalised:
#   arrangement reliability 0.7159  distinctiveness 0.1965  -> 0.1805
#   surface     reliability 0.8172  distinctiveness 0.2352  -> 0.2467
#   layout      reliability 0.7856  distinctiveness 0.3314  -> 0.3341
#   size        reliability 0.9966  distinctiveness 0.0  -> 0.0212
#   fragments   reliability 0.9323  distinctiveness 0.1818  -> 0.2175
# The PEAK-FRAGMENT group (the soft 3-D population over the peak fragments)
# is the MOST RELIABLE of the shape-like groups (0.9323 against the chain
# shape group's 0.7461): the peaks recur across views where the chains'
# members do not, which is exactly why the fragment map is built from them.
# The size is the MOST reliable group (an extent barely moves under a shift)
# and the LEAST distinctive (it separates almost nothing on its own), so it
# gets the smallest share -- which is what the product rule says.
ASPECT_V3_W_SIZE: float = 0.0203
# The PEAK-FRAGMENT group: the soft 3-D population over the peak fragments
# (the angular position around the energy centre x the signed curvature x
# the orientation relative to the radial direction). Its weight is
# calibrated with the others; it starts at zero and the calibration decides.
ASPECT_V3_W_FRAGMENTS: float = 0.2469

# [SCORER OF RECORD] The parity gate was MET on 2026-10-20 and the single
# permitted switch was TAKEN: the fused descriptor (ASPECT_V3_ENABLED) is
# the scorer of record. Recorded here so the switch state is a fact of the
# tree rather than an inference from a document.
ASPECT_SCORER_OF_RECORD: str = "fused"

# [W2/D + W2/F] The middle-tier groups and the per-group corpus nulls.
#
# WEIGHTS: the label-free calibration of diagnostics/_calibrate.py on the
# DEV split (each group's weight is its reliability under the five
# pre-registered perturbations times its distinctiveness -- the
# nearest-neighbour margin; no class label is consulted), renormalised
# over the RETAINED groups.
#
# RETIRED (measured on dev, 2026-10-21, with the calibrated kernel):
#   * the MIDDLE TIER (pairs, texture2) is retired to weight 0. It was
#     built and measured: the fragment-PAIR histogram scores 0.1823 on
#     its own (chance 0.125) and DILUTES the fusion (-0.0052); the
#     second-order texture autocorrelation scores 0.2552 on its own
#     and is neutral (+0.0001). The implementation stays in the tree,
#     measured and available.
#   * the per-group CORPUS NULL correction is OFF (the table is empty).
#     It was tested: chance-correcting each group against its own null
#     costs 0.099 overall (0.7604) and makes the fusion worse than its
#     own best group. The nulls are kept in the manifest as the
#     evidence for that decision.
#   * the CHAIN-based shape group stays retired (weight 0): a chain's
#     members change with the view, so the group was not informative.
#
# The ARRANGEMENT group is RETAINED: with its kernel calibrated to the
# measured radius and bearing spread it ADDS (+0.0110 overall, +0.0277
# on the quadruped group) where before it diluted.
#
# Manifest: diagnostics/_calibration_manifest_raw.json (scale: raw)
ASPECT_V3_W_PAIRS: float = 0.0000
ASPECT_V3_W_TEXTURE2: float = 0.0000
ASPECT_V3_GROUP_NULL: dict = {}
# =============================================================================
# [TIER + DEPTH] The two NEW groups: the MIDDLE TIER (the assemblies over
# fragment populations) and the STATIC DEPTH CUES.
#
# THEIR WEIGHTS come from the SAME label-free calibration as every other
# group (diagnostics/_calibrate.py: reliability x distinctiveness, both
# measured on the dev split, no label consulted). A group that does not
# earn its weight is retired to 0, exactly as the pair histogram was.
#
# The per-group CORPUS NULL correction stays OFF for these groups too: the
# null correction was MEASURED to cost 0.099 overall (0.7604 against 0.8599
# fused), so the shipped decision is that every group is scored raw. The new
# groups' own corpus nulls are RECORDED below (for the report and for the
# calibration manifest), not applied.
#
# The MIDDLE TIER's INTERNAL structure (the corpus's fragment-type
# co-occurrence and the formations the MDL admitted) is a corpus-derived
# constant: it is measured on the dev corpus by diagnostics/_tier_corpus.py,
# label-free, and installed here.
# =============================================================================
# [TIER+DEPTH CONSTANTS BEGIN] -- written by diagnostics/_tier_install.py
# from the measured manifests (diagnostics/_tier_corpus.json,
# diagnostics/_tier_calibration.json, diagnostics/_depth_gate.json and
# diagnostics/_calibration_manifest_raw.json). Do not hand-edit.
# [TIER] The corpus: 84 fragment types, 1759 null-calibrated links above the corpus's
# independence null (0.070112), and the 54 formations the EXISTING MDL shadow
# admitted (diagnostics/_tier_corpus.py, the dev corpus, label-free).
ASPECT_TIER_CORPUS: dict = {
    "null": 0.070112,
    "n_types": 84,
    "n_links": 1759,
    "n_formations": 54,
    "links": (
        ((2, 0.060428), (3, 0.020937), (4, 0.013166), (5, 0.028707), (6, 0.017099), (7, 0.010277), (9, 0.000519), (14, 0.03109), (15, 0.005422), (17, 0.013166), (18, 0.009808), (19, 0.018587), (21, 0.008), (22, 0.0268), (23, 0.032343), (26, 0.012415), (28, 0.035493), (29, 0.039558), (30, 0.012508), (31, 0.011793), (34, 0.024), (36, 0.00964), (37, 0.00578), (53, 0.003331), (65, 0.002538), (66, 0.00653), (67, 0.006158), (68, 0.02965), (70, 0.04), (71, 0.043072), (73, 0.007961), (74, 0.000612), (75, 0.003717), (76, 0.012621), (77, 0.028707), (78, 0.030097), (79, 0.028308), (81, 0.011475), (82, 0.018044), (83, 0.047796)),
        ((1, 0.060428), (3, 0.045716), (4, 0.03826), (5, 0.03826), (6, 0.052518), (7, 0.015399), (9, 0.018144), (10, 0.010417), (13, 0.024007), (14, 0.010497), (17, 0.008439), (18, 0.038126), (19, 0.042611), (20, 0.029289), (21, 0.005693), (22, 0.031303), (23, 0.01586), (26, 0.01136), (27, 0.015789), (28, 0.026035), (29, 0.015716), (31, 0.008878), (34, 0.005693), (36, 0.010417), (37, 0.006027), (41, 0.002983), (42, 0.004975), (53, 0.001417), (58, 0.018353), (60, 0.011159), (63, 0.005222), (66, 0.001275), (68, 0.003888), (70, 0.013283), (71, 0.007453), (74, 0.00645), (77, 0.008439), (78, 0.05558), (81, 0.011227), (82, 0.01109), (83, 0.010497)),
        ((1, 0.020937), (2, 0.045716), (4, 0.001156), (5, 0.030108), (7, 0.017693), (9, 0.00695), (12, 0.001071), (13, 0.029595), (14, 0.012885), (15, 0.016173), (18, 0.027124), (19, 0.002671), (20, 0.050193), (21, 0.012797), (22, 0.011408), (23, 0.018578), (25, 0.008373), (27, 0.009881), (28, 0.024681), (31, 0.015445), (38, 0.001239), (39, 0.009775), (45, 0.005525), (47, 0.001198), (52, 0.005515), (58, 0.015696), (63, 0.01737), (65, 0.001198), (67, 0.006946), (71, 0.000894), (73, 0.006945), (75, 0.002671), (78, 0.005442), (82, 0.00408), (83, 0.005463)),
        ((1, 0.013166), (2, 0.03826), (3, 0.001156), (5, 0.02287), (6, 0.043033), (7, 0.002345), (9, 0.022346), (10, 0.015894), (11, 0.005474), (12, 0.008416), (13, 0.021508), (14, 0.005463), (15, 0.008487), (17, 0.008394), (18, 0.012711), (19, 0.009795), (20, 0.027027), (22, 0.018841), (25, 0.015507), (27, 0.031883), (28, 0.009903), (31, 0.001279), (34, 0.02011), (35, 0.006947), (37, 0.00406), (38, 0.001239), (45, 0.012628), (46, 0.014039), (47, 0.015569), (50, 0.016173), (51, 0.008428), (60, 0.015507), (65, 0.008383), (68, 0.001239), (70, 0.005484), (71, 0.008463), (74, 0.006945), (77, 0.001156)),
        ((1, 0.028707), (2, 0.03826), (3, 0.030108), (4, 0.02287), (6, 0.011657), (7, 0.002345), (9, 0.030044), (10, 0.030805), (11, 0.005474), (13, 0.029595), (17, 0.001156), (18, 0.012711), (19, 0.03829), (20, 0.011583), (21, 0.02011), (23, 0.004039), (25, 0.001239), (27, 0.024549), (28, 0.002514), (36, 0.015894), (38, 0.001239), (46, 0.006945), (47, 0.001198), (52, 0.005515), (74, 0.006945), (75, 0.002671), (77, 0.008394), (78, 0.03558), (79, 0.017139), (81, 0.005525), (82, 0.011245), (83, 0.020307)),
        ((1, 0.017099), (2, 0.052518), (4, 0.043033), (5, 0.011657), (10, 0.026678), (11, 0.030275), (13, 0.063433), (14, 0.006838), (17, 0.035189), (18, 0.047947), (19, 0.013084), (20, 0.009709), (21, 0.02834), (22, 0.044663), (23, 0.030035), (26, 0.002209), (27, 0.027469), (29, 0.024755), (30, 0.001664), (31, 0.007556), (34, 0.004049), (35, 0.03483), (36, 0.000837), (50, 0.016315), (53, 0.004608), (60, 0.008864), (68, 0.001356), (69, 0.02188), (70, 0.012146), (77, 0.027345), (78, 0.02775), (79, 0.049584), (81, 0.021417), (82, 0.011198), (83, 0.040792)),
        ((1, 0.010277), (2, 0.015399), (3, 0.017693), (4, 0.002345), (5, 0.002345), (9, 0.089634), (10, 0.031947), (11, 0.045242), (12, 0.036496), (13, 0.034324), (17, 0.002345), (21, 0.007874), (25, 0.015017), (28, 0.013699), (31, 0.024666), (33, 0.020212), (34, 0.015748), (35, 0.016874), (36, 0.015399), (37, 0.017143), (38, 0.007612), (44, 0.024762), (49, 0.002747), (57, 0.030967), (60, 0.000206), (68, 0.000206), (70, 0.023622), (71, 0.001196), (76, 0.038752), (77, 0.017693), (78, 0.030246), (79, 0.003245), (82, 0.012058), (83, 0.01045)),
        ((1, 0.000519), (2, 0.018144), (3, 0.00695), (4, 0.022346), (5, 0.030044), (7, 0.089634), (10, 0.051427), (11, 0.04086), (12, 0.04032), (13, 0.051661), (14, 0.021694), (17, 0.014648), (18, 0.002749), (19, 0.02403), (22, 0.009515), (23, 0.011246), (25, 0.013089), (28, 0.00079), (31, 0.023284), (35, 0.00446), (36, 0.026465), (38, 0.013089), (42, 0.006369), (44, 0.006686), (46, 0.005181), (49, 0.022099), (50, 0.022256), (51, 0.021296), (52, 0.013391), (60, 0.005668), (61, 0.000998), (65, 0.002519), (66, 0.00617), (68, 0.020509), (71, 0.00277), (76, 0.015224), (78, 0.00666), (79, 0.015304), (82, 0.024797), (83, 0.021694)),
        ((2, 0.010417), (4, 0.015894), (5, 0.030805), (6, 0.026678), (7, 0.031947), (9, 0.051427), (11, 0.038821), (12, 0.028526), (13, 0.04225), (15, 0.020916), (17, 0.000984), (18, 0.015928), (19, 0.028105), (20, 0.029289), (21, 0.005693), (23, 0.008347), (27, 0.00053), (31, 0.008878), (33, 0.001832), (36, 0.002563), (43, 0.039265), (44, 0.006027), (50, 0.012619), (51, 0.000215), (53, 0.001417), (57, 0.002124), (71, 0.039731), (77, 0.045716), (78, 0.03157), (81, 0.00401), (83, 0.033871)),
        ((4, 0.005474), (5, 0.005474), (6, 0.030275), (7, 0.045242), (9, 0.04086), (10, 0.038821), (12, 0.044364), (13, 0.054173), (15, 0.043056), (20, 0.012146), (21, 0.020561), (25, 0.011475), (27, 0.008864), (29, 0.003592), (31, 9.9e-05), (34, 0.005607), (35, 0.012149), (39, 0.016384), (42, 0.004859), (43, 0.005887), (44, 0.002293), (49, 0.002558), (51, 0.003592), (52, 0.007396), (53, 0.002209), (61, 0.008167), (77, 0.005474), (78, 0.03167), (83, 0.014536)),
        ((3, 0.001071), (4, 0.008416), (7, 0.036496), (9, 0.04032), (10, 0.028526), (11, 0.044364), (13, 0.056974), (15, 0.010474), (17, 0.008416), (20, 0.02008), (21, 0.01676), (28, 0.002676), (30, 0.007867), (31, 0.008618), (33, 0.007239), (35, 0.008761), (43, 0.018844), (44, 0.012346), (46, 0.006699), (47, 0.025455), (49, 0.022901), (50, 0.026434), (51, 0.023344), (52, 0.002259), (55, 0.012608), (58, 0.013292), (59, 0.004773), (60, 0.013353), (61, 0.016219), (62, 0.007121), (63, 0.0), (65, 0.018182), (66, 0.005595), (67, 0.00167), (75, 0.000898), (79, 0.007867), (82, 0.01479)),
        ((2, 0.024007), (3, 0.029595), (4, 0.021508), (5, 0.029595), (6, 0.063433), (7, 0.034324), (9, 0.051661), (10, 0.04225), (11, 0.054173), (12, 0.056974), (15, 0.058618), (17, 0.005335), (19, 0.002854), (20, 0.048128), (21, 0.014737), (22, 0.018325), (27, 0.002959), (33, 0.002089), (35, 0.025395), (36, 0.024007), (37, 0.0005), (38, 0.012808), (39, 0.013953), (43, 0.008543), (52, 0.002095), (60, 0.005155), (77, 0.005335), (78, 0.016446), (79, 0.015342)),
        ((1, 0.03109), (2, 0.010497), (3, 0.012885), (4, 0.005463), (6, 0.006838), (9, 0.021694), (15, 0.065255), (17, 0.049995), (18, 0.027226), (19, 0.016275), (20, 0.041322), (22, 0.038656), (23, 0.035714), (25, 0.021247), (26, 0.005721), (27, 0.021698), (28, 0.025056), (29, 0.007268), (31, 0.01095), (33, 0.00346), (34, 0.018868), (36, 0.010497), (37, 0.017544), (38, 0.006747), (39, 0.013209), (41, 0.016935), (42, 0.021696), (43, 0.008028), (44, 0.00277), (55, 0.002272), (61, 0.012823), (65, 0.00978), (66, 0.004777), (67, 0.014806), (68, 0.021247), (73, 0.00868), (75, 0.016275), (76, 0.000881), (77, 0.012885), (78, 0.02467), (79, 0.01842), (82, 0.014399), (83, 0.002363)),
        ((1, 0.005422), (3, 0.016173), (4, 0.008487), (10, 0.020916), (11, 0.043056), (12, 0.010474), (13, 0.058618), (14, 0.065255), (17, 0.023859), (18, 0.01172), (19, 0.010157), (20, 0.013699), (26, 0.001497), (27, 0.014243), (28, 0.003208), (30, 0.009264), (33, 0.012464), (34, 0.013807), (36, 0.004322), (38, 0.006641), (39, 0.020112), (43, 0.017008), (44, 0.000477), (50, 0.017465), (51, 0.015593), (53, 0.0031), (59, 0.002445), (61, 0.00868), (65, 0.011321), (67, 0.030456), (75, 0.00277), (76, 0.009957), (77, 0.008487), (79, 0.032667), (81, 0.02445), (82, 0.003434), (83, 0.007858)),
        ((1, 0.013166), (2, 0.008439), (4, 0.008394), (5, 0.001156), (6, 0.035189), (7, 0.002345), (9, 0.014648), (10, 0.000984), (12, 0.008416), (13, 0.005335), (14, 0.049995), (15, 0.023859), (18, 0.019918), (19, 0.016919), (20, 0.003861), (21, 0.012797), (22, 0.003975), (23, 0.004039), (25, 0.015507), (26, 0.028074), (27, 0.009881), (29, 0.001028), (30, 0.009859), (31, 0.008362), (33, 0.012588), (34, 0.034735), (38, 0.001239), (39, 0.002702), (43, 0.006948), (44, 0.011276), (50, 0.000801), (51, 0.015827), (54, 0.006946), (57, 0.002414), (58, 0.015696), (59, 0.005525), (60, 0.001239), (65, 0.001198), (68, 0.001239), (73, 0.006945), (74, 0.014039), (75, 0.009795), (76, 0.012976), (79, 0.017139), (81, 0.012628), (82, 0.01841), (83, 0.012885)),
        ((1, 0.009808), (2, 0.038126), (3, 0.027124), (4, 0.012711), (5, 0.012711), (6, 0.047947), (9, 0.002749), (10, 0.015928), (14, 0.027226), (15, 0.01172), (17, 0.019918), (19, 0.012433), (21, 0.025455), (22, 0.011171), (23, 0.045016), (25, 0.018279), (26, 0.0084), (28, 0.001733), (29, 0.029808), (30, 0.007546), (31, 0.003338), (37, 0.000898), (39, 0.004608), (41, 0.005686), (42, 0.001862), (43, 0.007203), (44, 0.000898), (45, 0.000787), (47, 0.011933), (49, 0.009852), (50, 0.01172), (52, 0.01575), (54, 0.010654), (55, 0.013075), (57, 0.018931), (66, 0.013209), (70, 0.018182), (74, 0.009142), (75, 0.005329), (76, 0.014108), (79, 0.01479), (81, 0.007874), (82, 0.021623), (83, 0.005118)),
        ((1, 0.018587), (2, 0.042611), (3, 0.002671), (4, 0.009795), (5, 0.03829), (6, 0.013084), (9, 0.02403), (10, 0.028105), (13, 0.002854), (14, 0.016275), (15, 0.010157), (17, 0.016919), (18, 0.012433), (20, 0.02963), (23, 0.007143), (25, 0.018535), (26, 0.005254), (27, 0.008977), (29, 0.018051), (36, 0.013599), (37, 0.011556), (42, 0.009107), (46, 0.00088), (58, 0.005367), (66, 0.000886), (73, 0.00088), (76, 0.014599), (77, 0.024043), (81, 0.014085), (82, 0.00885), (83, 0.001808)),
        ((2, 0.029289), (3, 0.050193), (4, 0.027027), (5, 0.011583), (6, 0.009709), (10, 0.029289), (11, 0.012146), (12, 0.02008), (13, 0.048128), (14, 0.041322), (15, 0.013699), (17, 0.003861), (19, 0.02963), (21, 0.015873), (22, 0.029046), (23, 0.03125), (25, 0.011152), (26, 0.007194), (27, 0.064), (28, 0.044898), (29, 0.008197), (30, 0.011765), (33, 0.01083), (34, 0.031746), (36, 0.020921), (37, 0.003831), (39, 0.010909), (44, 0.003831), (46, 0.003663), (47, 0.007576), (58, 0.023622), (63, 0.008333), (73, 0.003663), (75, 0.014815), (78, 0.025862), (81, 0.007353), (82, 0.015038)),
        ((1, 0.008), (2, 0.005693), (3, 0.012797), (5, 0.02011), (6, 0.02834), (7, 0.007874), (10, 0.005693), (11, 0.020561), (12, 0.01676), (13, 0.014737), (17, 0.012797), (18, 0.025455), (20, 0.015873), (22, 0.024575), (23, 0.022059), (25, 0.008977), (26, 0.010601), (27, 0.018587), (28, 0.009381), (29, 0.022556), (30, 0.020258), (31, 0.010676), (33, 0.00885), (34, 0.037037), (35, 0.067164), (37, 0.016393), (38, 0.001795), (41, 0.014925), (45, 0.014286), (50, 0.005917), (53, 0.007194), (63, 0.007576), (69, 0.019011), (71, 0.001934), (73, 0.023173), (76, 0.015385), (79, 0.020258), (81, 0.007143), (82, 0.00361)),
        ((1, 0.0268), (2, 0.031303), (3, 0.011408), (4, 0.018841), (6, 0.044663), (9, 0.009515), (13, 0.018325), (14, 0.038656), (17, 0.003975), (18, 0.011171), (20, 0.029046), (21, 0.024575), (23, 0.049085), (26, 0.012336), (27, 0.027335), (28, 0.015122), (29, 0.035783), (30, 0.039249), (31, 0.01026), (33, 0.017162), (34, 0.024575), (36, 0.007866), (37, 0.001387), (38, 0.013052), (39, 0.005416), (41, 0.022486), (45, 0.020016), (49, 0.018182), (53, 0.010709), (54, 0.013547), (60, 0.013052), (63, 0.002597), (65, 0.001224), (68, 0.005795), (71, 0.005957), (73, 0.007938), (76, 0.045515), (77, 0.018841), (78, 0.013699), (82, 0.005989), (83, 0.015398)),
        ((1, 0.032343), (2, 0.01586), (3, 0.018578), (5, 0.004039), (6, 0.030035), (9, 0.011246), (10, 0.008347), (14, 0.035714), (17, 0.004039), (18, 0.045016), (19, 0.007143), (20, 0.03125), (21, 0.022059), (22, 0.049085), (25, 0.012719), (26, 0.005486), (27, 0.011475), (28, 0.010744), (29, 0.016556), (30, 0.019512), (31, 0.013407), (39, 0.007874), (44, 0.007246), (45, 0.010285), (63, 0.01), (66, 0.0136), (71, 0.006791), (73, 0.011848), (75, 0.014286), (76, 0.004223), (77, 0.018578), (78, 0.011824), (82, 0.022364), (83, 0.013289)),
        ((3, 0.008373), (4, 0.015507), (5, 0.001239), (7, 0.015017), (9, 0.013089), (11, 0.011475), (14, 0.021247), (17, 0.015507), (18, 0.018279), (19, 0.018535), (20, 0.011152), (21, 0.008977), (23, 0.012719), (28, 0.009589), (29, 0.037588), (30, 0.018947), (31, 0.001075), (34, 0.001795), (35, 0.019624), (39, 0.002001), (42, 0.006393), (46, 0.000147), (51, 0.008643), (52, 0.001623), (54, 0.004985), (55, 0.007612), (57, 0.017215), (58, 0.010851), (66, 0.006848), (67, 0.012092), (74, 0.000147), (75, 0.004413), (76, 0.004473), (77, 0.008373), (79, 0.004625), (82, 0.007776)),
        ((1, 0.012415), (2, 0.01136), (6, 0.002209), (14, 0.005721), (15, 0.001497), (17, 0.028074), (18, 0.0084), (19, 0.005254), (20, 0.007194), (21, 0.010601), (22, 0.012336), (23, 0.005486), (28, 9.8e-05), (30, 0.012055), (31, 0.000194), (33, 0.001648), (34, 0.010601), (36, 0.004248), (39, 0.007668), (41, 0.001574), (42, 0.001783), (44, 0.007916), (45, 0.006221), (53, 0.004285), (54, 0.001855), (55, 0.001994), (58, 0.011571), (65, 0.002342), (69, 0.010872), (70, 0.003534), (73, 0.013699), (74, 0.006704), (75, 0.012259), (76, 0.022205), (81, 0.006221), (82, 0.017352), (83, 0.005721)),
        ((2, 0.015789), (3, 0.009881), (4, 0.031883), (5, 0.024549), (6, 0.027469), (10, 0.00053), (11, 0.008864), (13, 0.002959), (14, 0.021698), (15, 0.014243), (17, 0.009881), (19, 0.008977), (20, 0.064), (21, 0.018587), (22, 0.027335), (23, 0.011475), (28, 0.027536), (29, 0.018044), (30, 0.02433), (33, 0.014864), (34, 0.033457), (39, 0.018279), (41, 0.003331), (45, 0.005564), (51, 0.010491), (54, 0.010209), (58, 0.007612), (63, 0.002538), (66, 0.013997), (73, 0.036001), (74, 0.007438), (76, 0.024936), (77, 0.009881), (78, 0.032674)),
        ((1, 0.035493), (2, 0.026035), (3, 0.024681), (4, 0.009903), (5, 0.002514), (7, 0.013699), (9, 0.00079), (12, 0.002676), (14, 0.025056), (15, 0.003208), (18, 0.001733), (20, 0.044898), (21, 0.009381), (22, 0.015122), (23, 0.010744), (25, 0.009589), (26, 9.8e-05), (27, 0.027536), (29, 0.05243), (30, 0.023451), (31, 0.020165), (33, 0.033509), (34, 0.054409), (35, 0.000421), (36, 0.018305), (37, 0.021609), (39, 0.000843), (41, 0.007993), (45, 0.001596), (46, 0.0109), (47, 0.00609), (50, 0.019416), (58, 0.013801), (61, 9.8e-05), (65, 0.00609), (68, 0.009589), (70, 0.016886), (71, 0.010935), (73, 0.03957), (74, 0.0109), (75, 0.02615), (78, 0.002182), (81, 0.023144), (82, 0.032239)),
        ((1, 0.039558), (2, 0.015716), (6, 0.024755), (11, 0.003592), (14, 0.007268), (17, 0.001028), (18, 0.029808), (19, 0.018051), (20, 0.008197), (21, 0.022556), (22, 0.035783), (23, 0.016556), (25, 0.037588), (27, 0.018044), (28, 0.05243), (30, 0.074051), (31, 0.02664), (33, 0.018764), (34, 0.045113), (35, 0.028668), (36, 0.046717), (37, 0.034991), (38, 0.015879), (39, 0.00734), (41, 0.021079), (43, 0.013379), (50, 0.007458), (59, 0.000799), (66, 0.007098), (67, 0.017315), (68, 0.008643), (70, 0.015038), (71, 0.015656), (73, 0.010161), (74, 0.010161), (75, 0.039711), (77, 0.038027), (78, 0.022767), (81, 0.000799), (82, 0.016592), (83, 0.03805)),
        ((1, 0.012508), (6, 0.001664), (12, 0.007867), (15, 0.009264), (17, 0.009859), (18, 0.007546), (20, 0.011765), (21, 0.020258), (22, 0.039249), (23, 0.019512), (25, 0.018947), (26, 0.012055), (27, 0.02433), (28, 0.023451), (29, 0.074051), (31, 0.019828), (33, 0.038728), (34, 0.049724), (35, 0.035847), (36, 0.013338), (37, 0.020408), (38, 0.011786), (39, 0.01433), (41, 0.013597), (45, 0.016627), (46, 0.011116), (47, 0.01083), (49, 0.0), (50, 0.009264), (51, 0.029247), (54, 0.001959), (62, 0.000991), (63, 0.007519), (67, 0.023655), (70, 0.020258), (71, 0.034329), (74, 0.004002), (75, 0.027703), (76, 0.001271), (79, 0.010536), (81, 0.023753), (82, 0.021289)),
        ((1, 0.011793), (2, 0.008878), (3, 0.015445), (4, 0.001279), (6, 0.007556), (7, 0.024666), (9, 0.023284), (10, 0.008878), (11, 9.9e-05), (12, 0.008618), (14, 0.01095), (17, 0.008362), (18, 0.003338), (21, 0.010676), (22, 0.01026), (23, 0.013407), (25, 0.001075), (26, 0.000194), (28, 0.020165), (29, 0.02664), (30, 0.019828), (34, 0.017794), (35, 0.022205), (36, 0.001696), (38, 0.001075), (41, 0.000793), (57, 0.00261), (61, 0.000194), (62, 0.003054), (63, 0.016746), (65, 0.004706), (66, 0.012442), (67, 0.004022), (68, 0.015144), (69, 0.008185), (70, 0.010676), (71, 0.009141), (73, 0.0038), (74, 0.0038), (75, 0.008787), (76, 0.00401), (77, 0.008362), (78, 0.011227), (81, 0.00312), (82, 0.00607), (83, 0.018117)),
        ((7, 0.020212), (10, 0.001832), (12, 0.007239), (13, 0.002089), (14, 0.00346), (15, 0.012464), (17, 0.012588), (20, 0.01083), (21, 0.00885), (22, 0.017162), (26, 0.001648), (27, 0.014864), (28, 0.033509), (29, 0.018764), (30, 0.038728), (34, 0.023009), (35, 0.020891), (36, 0.016091), (37, 0.006605), (39, 0.021027), (41, 0.006701), (43, 0.001288), (45, 0.012451), (46, 0.005979), (47, 0.001172), (49, 0.009501), (50, 0.005256), (51, 0.004543), (54, 0.000635), (57, 0.00408), (60, 0.010864), (61, 0.001648), (62, 0.000302), (65, 0.001172), (67, 0.000635), (68, 0.003849), (71, 0.017872), (73, 0.012979), (74, 0.005979), (75, 0.011394), (81, 0.005447)),
        ((1, 0.024), (2, 0.005693), (4, 0.02011), (6, 0.004049), (7, 0.015748), (11, 0.005607), (14, 0.018868), (15, 0.013807), (17, 0.034735), (20, 0.031746), (21, 0.037037), (22, 0.024575), (25, 0.001795), (26, 0.010601), (27, 0.033457), (28, 0.054409), (29, 0.045113), (30, 0.049724), (31, 0.017794), (33, 0.023009), (35, 0.022388), (36, 0.020873), (37, 0.038251), (38, 0.008977), (39, 0.012433), (41, 0.007463), (43, 0.003802), (46, 0.016043), (50, 0.005917), (51, 0.007519), (54, 0.005445), (58, 0.01107), (62, 0.004016), (68, 0.016158), (70, 0.02963), (71, 0.009671), (73, 0.008913), (74, 0.001783), (75, 0.010753), (77, 0.005484), (79, 0.012891), (81, 0.007143), (82, 0.00361)),
        ((4, 0.006947), (6, 0.03483), (7, 0.016874), (9, 0.00446), (11, 0.012149), (12, 0.008761), (13, 0.025395), (21, 0.067164), (25, 0.019624), (28, 0.000421), (29, 0.028668), (30, 0.035847), (31, 0.022205), (33, 0.020891), (34, 0.022388), (36, 0.002983), (37, 0.062271), (38, 0.005206), (41, 0.014214), (42, 0.054264), (45, 0.003981), (52, 0.001206), (53, 0.00321), (59, 0.011146), (60, 0.012415), (63, 0.012755), (67, 0.000405), (70, 0.007463), (71, 0.004789), (75, 0.007194), (77, 0.021659), (79, 0.00618), (81, 0.018312), (83, 0.016935)),
        ((1, 0.00964), (2, 0.010417), (5, 0.015894), (6, 0.000837), (7, 0.015399), (9, 0.026465), (10, 0.002563), (13, 0.024007), (14, 0.010497), (15, 0.004322), (19, 0.013599), (20, 0.020921), (22, 0.007866), (26, 0.004248), (28, 0.018305), (29, 0.046717), (30, 0.013338), (31, 0.001696), (33, 0.016091), (34, 0.020873), (35, 0.002983), (37, 0.035698), (38, 0.011159), (39, 0.011294), (41, 0.041329), (43, 0.023515), (57, 0.002124), (58, 0.003251), (59, 0.025662), (60, 0.011159), (61, 0.01136), (63, 0.013055), (66, 0.015962), (68, 0.01843), (73, 0.00645), (74, 0.013649), (78, 0.007559), (79, 0.013338), (83, 0.010497)),
        ((1, 0.00578), (2, 0.006027), (4, 0.00406), (7, 0.017143), (13, 0.0005), (14, 0.017544), (18, 0.000898), (19, 0.011556), (20, 0.003831), (21, 0.016393), (22, 0.001387), (28, 0.021609), (29, 0.034991), (30, 0.020408), (33, 0.006605), (34, 0.038251), (35, 0.062271), (36, 0.035698), (38, 0.024477), (41, 0.032967), (42, 0.043884), (43, 0.004643), (46, 0.001328), (47, 0.003584), (57, 0.000939), (60, 0.010236), (62, 0.002899), (66, 0.004922), (68, 0.003115), (70, 0.001821), (75, 0.011556), (77, 0.00406), (78, 0.011236), (81, 0.021277), (83, 0.00277)),
        ((3, 0.001239), (4, 0.001239), (5, 0.001239), (7, 0.007612), (9, 0.013089), (13, 0.012808), (14, 0.006747), (15, 0.006641), (17, 0.001239), (21, 0.001795), (22, 0.013052), (29, 0.015879), (30, 0.011786), (31, 0.001075), (34, 0.008977), (35, 0.005206), (36, 0.011159), (37, 0.024477), (41, 0.026832), (43, 0.002931), (45, 0.013312), (46, 0.000147), (63, 0.004843), (65, 0.013018), (68, 0.003485), (69, 0.024765), (70, 0.001795), (71, 0.00158), (73, 0.000147), (74, 0.000147), (75, 0.004413), (76, 0.026434), (77, 0.022641)),
        ((3, 0.009775), (11, 0.016384), (13, 0.013953), (14, 0.013209), (15, 0.020112), (17, 0.002702), (18, 0.004608), (20, 0.010909), (22, 0.005416), (23, 0.007874), (25, 0.002001), (26, 0.007668), (27, 0.018279), (28, 0.000843), (29, 0.00734), (30, 0.01433), (33, 0.021027), (34, 0.012433), (36, 0.011294), (41, 0.024139), (42, 0.000898), (43, 0.017823), (45, 0.010912), (46, 0.011538), (50, 0.012853), (51, 0.000198), (52, 0.014807), (54, 0.005242), (61, 0.000679), (66, 0.006508), (67, 0.005242), (68, 0.009029), (70, 0.005329), (71, 0.004858), (73, 0.004528), (75, 0.002634), (77, 0.002702), (78, 0.006797), (79, 0.01433), (82, 0.007139), (83, 0.013209)),
        ((2, 0.002983), (14, 0.016935), (18, 0.005686), (21, 0.014925), (22, 0.022486), (26, 0.001574), (27, 0.003331), (28, 0.007993), (29, 0.021079), (30, 0.013597), (31, 0.000793), (33, 0.006701), (34, 0.007463), (35, 0.014214), (36, 0.041329), (37, 0.032967), (38, 0.026832), (39, 0.024139), (42, 0.03876), (43, 0.054654), (45, 0.003981), (46, 0.013111), (47, 0.024272), (57, 0.022589), (58, 0.026424), (59, 0.003981), (65, 0.009709), (66, 0.033508), (67, 0.014998), (69, 0.031597), (71, 0.020461), (73, 0.013111), (74, 0.005959), (76, 0.019031), (83, 0.024555)),
        ((2, 0.004975), (9, 0.006369), (11, 0.004859), (14, 0.021696), (18, 0.001862), (19, 0.009107), (25, 0.006393), (26, 0.001783), (35, 0.054264), (37, 0.043884), (39, 0.000898), (41, 0.03876), (45, 0.007246), (49, 0.007937), (50, 0.034921), (52, 0.008264), (54, 0.019499), (55, 0.07173), (57, 0.034765), (58, 0.04), (59, 0.007246), (61, 0.008913), (63, 0.02381), (65, 0.007407), (66, 0.017544), (70, 0.019157), (74, 0.017164), (75, 0.009107), (77, 0.008451), (83, 0.005917)),
        ((10, 0.039265), (11, 0.005887), (12, 0.018844), (13, 0.008543), (14, 0.008028), (15, 0.017008), (17, 0.006948), (18, 0.007203), (29, 0.013379), (33, 0.001288), (34, 0.003802), (36, 0.023515), (37, 0.004643), (38, 0.002931), (39, 0.017823), (41, 0.054654), (44, 0.012071), (46, 0.012909), (47, 0.04914), (49, 0.026178), (51, 0.005611), (55, 0.00323), (57, 0.023099), (58, 0.009036), (59, 0.039326), (61, 0.003756), (62, 0.00784), (63, 0.034031), (65, 0.004914), (66, 0.022159), (67, 0.02453), (71, 0.020353), (75, 0.005445), (79, 0.019176), (81, 0.00321), (82, 0.002648), (83, 0.015839)),
        ((7, 0.024762), (9, 0.006686), (10, 0.006027), (11, 0.002293), (12, 0.012346), (14, 0.00277), (15, 0.000477), (17, 0.011276), (18, 0.000898), (20, 0.003831), (23, 0.007246), (26, 0.007916), (43, 0.012071), (45, 0.007092), (46, 0.008411), (49, 0.014815), (50, 0.000477), (51, 0.012891), (52, 0.007586), (53, 0.016043), (54, 0.009421), (55, 0.04), (57, 0.023474), (59, 0.014184), (62, 0.002899), (65, 0.003584), (66, 0.012081), (67, 0.009421), (73, 0.008411), (76, 0.003745), (79, 0.005896)),
        ((3, 0.005525), (4, 0.012628), (18, 0.000787), (21, 0.014286), (22, 0.020016), (23, 0.010285), (26, 0.006221), (27, 0.005564), (28, 0.001596), (30, 0.016627), (33, 0.012451), (35, 0.003981), (38, 0.013312), (39, 0.010912), (41, 0.003981), (42, 0.007246), (44, 0.007092), (46, 0.009368), (47, 0.002358), (49, 0.004808), (50, 0.00978), (51, 0.007987), (52, 0.011765), (53, 0.005486), (54, 0.015736), (55, 0.017915), (57, 0.004039), (58, 0.001585), (59, 0.008594), (60, 0.006265), (62, 0.002463), (65, 0.002358), (67, 0.001574), (71, 0.010509), (73, 0.002342), (81, 0.015625)),
        ((4, 0.014039), (5, 0.006945), (9, 0.005181), (12, 0.006699), (19, 0.00088), (20, 0.003663), (25, 0.000147), (28, 0.0109), (30, 0.011116), (33, 0.005979), (34, 0.016043), (37, 0.001328), (38, 0.000147), (39, 0.011538), (41, 0.013111), (43, 0.012909), (44, 0.008411), (45, 0.009368), (47, 0.024735), (49, 0.007194), (51, 0.010161), (52, 0.005729), (54, 0.009872), (55, 0.006695), (58, 0.003263), (60, 0.007188), (62, 0.00644), (66, 0.004267), (67, 0.016944), (70, 0.023173), (71, 0.01345), (73, 0.017113), (77, 0.006945), (78, 0.001206), (83, 0.00868)),
        ((3, 0.001198), (4, 0.015569), (5, 0.001198), (12, 0.025455), (18, 0.011933), (20, 0.007576), (28, 0.00609), (30, 0.01083), (33, 0.001172), (37, 0.003584), (41, 0.024272), (43, 0.04914), (45, 0.002358), (46, 0.024735), (49, 0.022059), (50, 0.018868), (53, 0.004739), (54, 0.020262), (55, 0.012563), (57, 0.054591), (58, 0.031325), (59, 0.016509), (61, 0.002342), (62, 0.022901), (66, 0.015458), (67, 0.013111), (70, 0.014493), (71, 0.008696), (74, 0.010601), (79, 0.00361)),
        ((7, 0.002747), (9, 0.022099), (11, 0.002558), (12, 0.022901), (18, 0.009852), (22, 0.018182), (30, 0.0), (33, 0.009501), (42, 0.007937), (43, 0.026178), (44, 0.014815), (45, 0.004808), (46, 0.007194), (47, 0.022059), (50, 0.033058), (51, 0.072165), (52, 0.043796), (53, 0.038835), (54, 0.034398), (55, 0.06044), (57, 0.053476), (58, 0.012563), (59, 0.004808), (60, 0.041162), (61, 0.018957), (62, 0.042373), (63, 0.046875), (65, 0.036765), (68, 0.012107), (69, 0.002618), (70, 0.007576), (82, 0.019512)),
        ((4, 0.016173), (6, 0.016315), (9, 0.022256), (10, 0.012619), (12, 0.026434), (15, 0.017465), (17, 0.000801), (18, 0.01172), (21, 0.005917), (28, 0.019416), (29, 0.007458), (30, 0.009264), (33, 0.005256), (34, 0.005917), (39, 0.012853), (42, 0.034921), (44, 0.000477), (45, 0.00978), (47, 0.018868), (49, 0.033058), (51, 0.080678), (52, 0.051797), (53, 0.017979), (54, 0.038031), (55, 0.111444), (58, 0.029038), (59, 0.02445), (60, 0.006641), (61, 0.00868), (62, 0.043376), (65, 0.026415), (68, 0.006641), (70, 0.013807), (73, 0.013248), (74, 0.020557), (75, 0.00277), (83, 0.024257)),
        ((4, 0.008428), (9, 0.021296), (10, 0.000215), (11, 0.003592), (12, 0.023344), (15, 0.015593), (17, 0.015827), (25, 0.008643), (27, 0.010491), (30, 0.029247), (33, 0.004543), (34, 0.007519), (39, 0.000198), (43, 0.005611), (44, 0.012891), (45, 0.007987), (46, 0.010161), (49, 0.072165), (50, 0.080678), (52, 0.033313), (53, 0.028203), (54, 0.024649), (55, 0.050496), (57, 0.018038), (58, 0.012058), (59, 0.029553), (60, 0.023116), (62, 0.018031), (63, 0.025773), (65, 0.012195), (67, 0.002648), (68, 0.015879), (69, 0.013379), (70, 0.030075), (71, 0.023594), (73, 0.002989), (74, 0.024507), (79, 0.006845), (82, 0.002023), (83, 0.022659)),
        ((3, 0.005515), (5, 0.005515), (9, 0.013391), (11, 0.007396), (12, 0.002259), (13, 0.002095), (18, 0.01575), (25, 0.001623), (35, 0.001206), (39, 0.014807), (42, 0.008264), (44, 0.007586), (45, 0.011765), (46, 0.005729), (49, 0.043796), (50, 0.051797), (51, 0.033313), (53, 0.021855), (54, 0.009648), (55, 0.04537), (57, 0.011374), (60, 0.001623), (61, 0.017831), (62, 0.012253), (63, 0.007299), (65, 0.017794), (68, 0.001623), (75, 0.002653), (79, 0.001347), (83, 0.009408)),
        ((1, 0.003331), (2, 0.001417), (6, 0.004608), (10, 0.001417), (11, 0.002209), (15, 0.0031), (21, 0.007194), (22, 0.010709), (26, 0.004285), (35, 0.00321), (44, 0.016043), (45, 0.005486), (47, 0.004739), (49, 0.038835), (50, 0.017979), (51, 0.028203), (52, 0.021855), (54, 0.010872), (55, 0.033856), (57, 0.021659), (58, 0.009174), (59, 0.005486), (60, 0.016703), (62, 0.01627), (63, 0.009709), (65, 0.011848), (67, 0.003756), (68, 0.009629), (69, 0.014998), (70, 0.007194), (71, 0.005932), (76, 0.016313), (79, 0.002989)),
        ((17, 0.006946), (18, 0.010654), (22, 0.013547), (25, 0.004985), (26, 0.001855), (27, 0.010209), (30, 0.001959), (33, 0.000635), (34, 0.005445), (39, 0.005242), (42, 0.019499), (44, 0.009421), (45, 0.015736), (46, 0.009872), (47, 0.020262), (49, 0.034398), (50, 0.038031), (51, 0.024649), (52, 0.009648), (53, 0.010872), (55, 0.046859), (57, 0.021881), (58, 0.007945), (59, 0.001574), (62, 0.011179), (65, 0.005959), (66, 5e-05), (67, 0.004724), (74, 0.002799)),
        ((12, 0.012608), (14, 0.002272), (18, 0.013075), (25, 0.007612), (26, 0.001994), (42, 0.07173), (43, 0.00323), (44, 0.04), (45, 0.017915), (46, 0.006695), (47, 0.012563), (49, 0.06044), (50, 0.111444), (51, 0.050496), (52, 0.04537), (53, 0.033856), (54, 0.046859), (57, 0.056694), (58, 0.046461), (59, 0.032573), (60, 0.007612), (61, 0.023534), (62, 0.066874), (65, 0.005025), (66, 0.008554), (67, 0.001471), (69, 0.00323), (74, 0.021302)),
        ((7, 0.030967), (10, 0.002124), (17, 0.002414), (18, 0.018931), (25, 0.017215), (31, 0.00261), (33, 0.00408), (36, 0.002124), (37, 0.000939), (41, 0.022589), (42, 0.034765), (43, 0.023099), (44, 0.023474), (45, 0.004039), (47, 0.054591), (49, 0.053476), (51, 0.018038), (52, 0.011374), (53, 0.021659), (54, 0.021881), (55, 0.056694), (58, 0.002345), (59, 0.018578), (61, 0.028379), (62, 0.058475), (63, 0.07754), (66, 0.020307), (67, 0.006948), (68, 0.002547), (69, 0.023099), (74, 0.028692), (75, 0.005484), (76, 0.028362), (79, 0.005419)),
        ((2, 0.018353), (3, 0.015696), (12, 0.013292), (17, 0.015696), (19, 0.005367), (20, 0.023622), (25, 0.010851), (26, 0.011571), (27, 0.007612), (28, 0.013801), (34, 0.01107), (36, 0.003251), (41, 0.026424), (42, 0.04), (43, 0.009036), (45, 0.001585), (46, 0.003263), (47, 0.031325), (49, 0.012563), (50, 0.029038), (51, 0.012058), (53, 0.009174), (54, 0.007945), (55, 0.046461), (57, 0.002345), (59, 0.008716), (62, 0.028534), (63, 0.005025), (65, 0.009639), (66, 0.018543), (70, 0.01845), (71, 0.000534), (73, 0.031741), (74, 0.038861), (77, 0.008405)),
        ((12, 0.004773), (15, 0.002445), (17, 0.005525), (29, 0.000799), (35, 0.011146), (36, 0.025662), (41, 0.003981), (42, 0.007246), (43, 0.039326), (44, 0.014184), (45, 0.008594), (47, 0.016509), (49, 0.004808), (50, 0.02445), (51, 0.029553), (53, 0.005486), (54, 0.001574), (55, 0.032573), (57, 0.018578), (58, 0.008716), (60, 0.006265), (61, 0.006221), (62, 0.024631), (63, 0.019231), (65, 0.016509), (66, 0.010212), (67, 0.022817), (68, 0.006265), (71, 0.010509), (79, 0.002375), (83, 0.0136)),
        ((2, 0.011159), (4, 0.015507), (6, 0.008864), (7, 0.000206), (9, 0.005668), (12, 0.013353), (13, 0.005155), (17, 0.001239), (22, 0.013052), (33, 0.010864), (35, 0.012415), (36, 0.011159), (37, 0.010236), (45, 0.006265), (46, 0.007188), (49, 0.041162), (50, 0.006641), (51, 0.023116), (52, 0.001623), (53, 0.016703), (55, 0.007612), (59, 0.006265), (61, 0.00477), (62, 0.012777), (65, 0.020118), (68, 0.031755), (69, 0.010209), (70, 0.008977), (71, 0.008922), (73, 0.000147), (74, 0.000147), (79, 0.004625), (82, 0.021951)),
        ((9, 0.000998), (11, 0.008167), (12, 0.016219), (14, 0.012823), (15, 0.00868), (28, 9.8e-05), (31, 0.000194), (33, 0.001648), (36, 0.01136), (39, 0.000679), (42, 0.008913), (43, 0.003756), (47, 0.002342), (49, 0.018957), (50, 0.00868), (52, 0.017831), (55, 0.023534), (57, 0.028379), (59, 0.006221), (60, 0.00477), (62, 0.018641), (63, 0.011848), (66, 0.009851), (68, 0.011778), (74, 0.006704), (75, 0.005254), (76, 0.000793)),
        ((12, 0.007121), (30, 0.000991), (31, 0.003054), (33, 0.000302), (34, 0.004016), (37, 0.002899), (43, 0.00784), (44, 0.002899), (45, 0.002463), (46, 0.00644), (47, 0.022901), (49, 0.042373), (50, 0.043376), (51, 0.018031), (52, 0.012253), (53, 0.01627), (54, 0.011179), (55, 0.066874), (57, 0.058475), (58, 0.028534), (59, 0.024631), (60, 0.012777), (61, 0.018641), (63, 0.016949), (65, 0.007634), (67, 0.011179), (69, 0.00784), (70, 0.028112), (71, 0.000372), (74, 0.013799), (76, 0.032258), (81, 0.002463)),
        ((2, 0.005222), (3, 0.01737), (12, 0.0), (20, 0.008333), (21, 0.007576), (22, 0.002597), (23, 0.01), (27, 0.002538), (30, 0.007519), (31, 0.016746), (35, 0.012755), (36, 0.013055), (38, 0.004843), (42, 0.02381), (43, 0.034031), (49, 0.046875), (51, 0.025773), (52, 0.007299), (53, 0.009709), (57, 0.07754), (58, 0.005025), (59, 0.019231), (61, 0.011848), (62, 0.016949), (65, 0.022059), (66, 0.00978), (67, 0.004914), (68, 0.012107), (69, 0.034031), (73, 0.014388), (75, 0.028986), (76, 0.042553), (78, 0.00266), (81, 0.012019), (82, 0.004878), (83, 0.005181)),
        ((1, 0.002538), (3, 0.001198), (4, 0.008383), (9, 0.002519), (12, 0.018182), (14, 0.00978), (15, 0.011321), (17, 0.001198), (22, 0.001224), (26, 0.002342), (28, 0.00609), (31, 0.004706), (33, 0.001172), (38, 0.013018), (41, 0.009709), (42, 0.007407), (43, 0.004914), (44, 0.003584), (45, 0.002358), (49, 0.036765), (50, 0.026415), (51, 0.012195), (52, 0.017794), (53, 0.011848), (54, 0.005959), (55, 0.005025), (58, 0.009639), (59, 0.016509), (60, 0.020118), (62, 0.007634), (63, 0.022059), (66, 0.008323), (67, 0.013111), (68, 0.020118), (70, 0.007246), (71, 0.008696), (73, 0.010601), (77, 0.001198), (81, 0.009434), (82, 0.009501), (83, 0.017115)),
        ((1, 0.00653), (2, 0.001275), (9, 0.00617), (12, 0.005595), (14, 0.004777), (18, 0.013209), (19, 0.000886), (23, 0.0136), (25, 0.006848), (27, 0.013997), (29, 0.007098), (31, 0.012442), (36, 0.015962), (37, 0.004922), (39, 0.006508), (41, 0.033508), (42, 0.017544), (43, 0.022159), (44, 0.012081), (46, 0.004267), (47, 0.015458), (54, 5e-05), (55, 0.008554), (57, 0.020307), (58, 0.018543), (59, 0.010212), (61, 0.009851), (63, 0.00978), (65, 0.008323), (67, 0.007192), (68, 0.021036), (69, 0.014806), (70, 0.001808), (71, 0.004283), (73, 0.011329), (74, 0.025452), (77, 0.016991), (78, 0.000411), (83, 0.02673)),
        ((1, 0.006158), (3, 0.006946), (12, 0.00167), (14, 0.014806), (15, 0.030456), (25, 0.012092), (29, 0.017315), (30, 0.023655), (31, 0.004022), (33, 0.000635), (35, 0.000405), (39, 0.005242), (41, 0.014998), (43, 0.02453), (44, 0.009421), (45, 0.001574), (46, 0.016944), (47, 0.013111), (51, 0.002648), (53, 0.003756), (54, 0.004724), (55, 0.001471), (57, 0.006948), (59, 0.022817), (62, 0.011179), (63, 0.004914), (65, 0.013111), (66, 0.007192), (69, 0.017141), (71, 0.013135), (73, 0.002799), (74, 0.002799), (75, 0.01331), (76, 0.002069), (77, 0.006946), (79, 0.016423), (81, 0.001574), (82, 0.001288)),
        ((1, 0.02965), (2, 0.003888), (4, 0.001239), (6, 0.001356), (7, 0.000206), (9, 0.020509), (14, 0.021247), (17, 0.001239), (22, 0.005795), (28, 0.009589), (29, 0.008643), (31, 0.015144), (33, 0.003849), (34, 0.016158), (36, 0.01843), (37, 0.003115), (38, 0.003485), (39, 0.009029), (49, 0.012107), (50, 0.006641), (51, 0.015879), (52, 0.001623), (53, 0.009629), (57, 0.002547), (59, 0.006265), (60, 0.031755), (61, 0.011778), (63, 0.012107), (65, 0.020118), (66, 0.021036), (69, 0.024765), (70, 0.037702), (71, 0.00158), (73, 0.014229), (74, 0.007188), (76, 0.004473), (82, 0.000689), (83, 0.028497)),
        ((6, 0.02188), (21, 0.019011), (26, 0.010872), (31, 0.008185), (38, 0.024765), (41, 0.031597), (49, 0.002618), (51, 0.013379), (53, 0.014998), (55, 0.00323), (57, 0.023099), (60, 0.010209), (62, 0.00784), (63, 0.034031), (66, 0.014806), (67, 0.017141), (68, 0.024765), (70, 0.003802), (71, 0.012257), (73, 0.027319), (74, 0.020114), (76, 0.036574), (79, 0.019176), (83, 0.000217)),
        ((1, 0.04), (2, 0.013283), (4, 0.005484), (6, 0.012146), (7, 0.023622), (18, 0.018182), (26, 0.003534), (28, 0.016886), (29, 0.015038), (30, 0.020258), (31, 0.010676), (34, 0.02963), (35, 0.007463), (37, 0.001821), (38, 0.001795), (39, 0.005329), (42, 0.019157), (46, 0.023173), (47, 0.014493), (49, 0.007576), (50, 0.013807), (51, 0.030075), (53, 0.007194), (58, 0.01845), (60, 0.008977), (62, 0.028112), (65, 0.007246), (66, 0.001808), (68, 0.037702), (69, 0.003802), (71, 0.032882), (73, 0.001783), (74, 0.044563), (75, 0.003584), (77, 0.02011), (78, 0.030769), (79, 0.005525), (81, 0.014286), (82, 0.039711), (83, 0.026415)),
        ((1, 0.043072), (2, 0.007453), (3, 0.000894), (4, 0.008463), (7, 0.001196), (9, 0.00277), (10, 0.039731), (21, 0.001934), (22, 0.005957), (23, 0.006791), (28, 0.010935), (29, 0.015656), (30, 0.034329), (31, 0.009141), (33, 0.017872), (34, 0.009671), (35, 0.004789), (38, 0.00158), (39, 0.004858), (41, 0.020461), (43, 0.020353), (45, 0.010509), (46, 0.01345), (47, 0.008696), (51, 0.023594), (53, 0.005932), (58, 0.000534), (59, 0.010509), (60, 0.008922), (62, 0.000372), (65, 0.008696), (66, 0.004283), (67, 0.013135), (68, 0.00158), (69, 0.012257), (70, 0.032882), (73, 0.020704), (75, 0.019213), (76, 0.00872), (77, 0.000894), (81, 0.003234), (83, 0.065143)),
        ((1, 0.007961), (3, 0.006945), (14, 0.00868), (17, 0.006945), (19, 0.00088), (20, 0.003663), (21, 0.023173), (22, 0.007938), (23, 0.011848), (26, 0.013699), (27, 0.036001), (28, 0.03957), (29, 0.010161), (31, 0.0038), (33, 0.012979), (34, 0.008913), (36, 0.00645), (38, 0.000147), (39, 0.004528), (41, 0.013111), (44, 0.008411), (45, 0.002342), (46, 0.017113), (50, 0.013248), (51, 0.002989), (58, 0.031741), (60, 0.000147), (63, 0.014388), (65, 0.010601), (66, 0.011329), (67, 0.002799), (68, 0.014229), (69, 0.027319), (70, 0.001783), (71, 0.020704), (74, 0.024133), (75, 0.00088), (76, 0.022919), (82, 0.012055), (83, 0.00868)),
        ((1, 0.000612), (2, 0.00645), (4, 0.006945), (5, 0.006945), (17, 0.014039), (18, 0.009142), (25, 0.000147), (26, 0.006704), (27, 0.007438), (28, 0.0109), (29, 0.010161), (30, 0.004002), (31, 0.0038), (33, 0.005979), (34, 0.001783), (36, 0.013649), (38, 0.000147), (41, 0.005959), (42, 0.017164), (47, 0.010601), (50, 0.020557), (51, 0.024507), (54, 0.002799), (55, 0.021302), (57, 0.028692), (58, 0.038861), (60, 0.000147), (61, 0.006704), (62, 0.013799), (66, 0.025452), (67, 0.002799), (68, 0.007188), (69, 0.020114), (70, 0.044563), (73, 0.024133), (75, 0.00088), (76, 0.008444), (79, 0.004002), (82, 0.004999)),
        ((1, 0.003717), (3, 0.002671), (5, 0.002671), (12, 0.000898), (14, 0.016275), (15, 0.00277), (17, 0.009795), (18, 0.005329), (20, 0.014815), (23, 0.014286), (25, 0.004413), (26, 0.012259), (28, 0.02615), (29, 0.039711), (30, 0.027703), (31, 0.008787), (33, 0.011394), (34, 0.010753), (35, 0.007194), (37, 0.011556), (38, 0.004413), (39, 0.002634), (42, 0.009107), (43, 0.005445), (50, 0.00277), (52, 0.002653), (57, 0.005484), (61, 0.005254), (63, 0.028986), (67, 0.01331), (70, 0.003584), (71, 0.019213), (73, 0.00088), (74, 0.00088), (78, 0.014599), (81, 0.021127), (82, 0.015929), (83, 0.001808)),
        ((1, 0.012621), (7, 0.038752), (9, 0.015224), (14, 0.000881), (15, 0.009957), (17, 0.012976), (18, 0.014108), (19, 0.014599), (21, 0.015385), (22, 0.045515), (23, 0.004223), (25, 0.004473), (26, 0.022205), (27, 0.024936), (30, 0.001271), (31, 0.00401), (38, 0.026434), (41, 0.019031), (44, 0.003745), (53, 0.016313), (57, 0.028362), (61, 0.000793), (62, 0.032258), (63, 0.042553), (67, 0.002069), (68, 0.004473), (69, 0.036574), (71, 0.00872), (73, 0.022919), (74, 0.008444)),
        ((1, 0.028707), (2, 0.008439), (4, 0.001156), (5, 0.008394), (6, 0.027345), (7, 0.017693), (10, 0.045716), (11, 0.005474), (13, 0.005335), (14, 0.012885), (15, 0.008487), (19, 0.024043), (22, 0.018841), (23, 0.018578), (25, 0.008373), (27, 0.009881), (29, 0.038027), (31, 0.008362), (34, 0.005484), (35, 0.021659), (37, 0.00406), (38, 0.022641), (39, 0.002702), (42, 0.008451), (46, 0.006945), (58, 0.008405), (65, 0.001198), (66, 0.016991), (67, 0.006946), (70, 0.02011), (71, 0.000894), (78, 0.028045), (81, 0.012628), (82, 0.00408), (83, 0.020307)),
        ((1, 0.030097), (2, 0.05558), (3, 0.005442), (5, 0.03558), (6, 0.02775), (7, 0.030246), (9, 0.00666), (10, 0.03157), (11, 0.03167), (13, 0.016446), (14, 0.02467), (20, 0.025862), (22, 0.013699), (23, 0.011824), (27, 0.032674), (28, 0.002182), (29, 0.022767), (31, 0.011227), (36, 0.007559), (37, 0.011236), (39, 0.006797), (46, 0.001206), (63, 0.00266), (66, 0.000411), (70, 0.030769), (75, 0.014599), (77, 0.028045), (79, 0.016518), (81, 0.020161), (82, 0.010664), (83, 0.02467)),
        ((1, 0.028308), (5, 0.017139), (6, 0.049584), (7, 0.003245), (9, 0.015304), (12, 0.007867), (13, 0.015342), (14, 0.01842), (15, 0.032667), (17, 0.017139), (18, 0.01479), (21, 0.020258), (25, 0.004625), (30, 0.010536), (34, 0.012891), (35, 0.00618), (36, 0.013338), (39, 0.01433), (43, 0.019176), (44, 0.005896), (47, 0.00361), (51, 0.006845), (52, 0.001347), (53, 0.002989), (57, 0.005419), (59, 0.002375), (60, 0.004625), (67, 0.016423), (69, 0.019176), (70, 0.005525), (74, 0.004002), (78, 0.016518), (81, 0.016627), (82, 0.042879), (83, 0.003434)),
        ((1, 0.011475), (2, 0.011227), (5, 0.005525), (6, 0.021417), (10, 0.00401), (15, 0.02445), (17, 0.012628), (18, 0.007874), (19, 0.014085), (20, 0.007353), (21, 0.007143), (26, 0.006221), (28, 0.023144), (29, 0.000799), (30, 0.023753), (31, 0.00312), (33, 0.005447), (34, 0.007143), (35, 0.018312), (37, 0.021277), (43, 0.00321), (45, 0.015625), (62, 0.002463), (63, 0.012019), (65, 0.009434), (67, 0.001574), (70, 0.014286), (71, 0.003234), (75, 0.021127), (77, 0.012628), (78, 0.020161), (79, 0.016627), (82, 0.025118)),
        ((1, 0.018044), (2, 0.01109), (3, 0.00408), (5, 0.011245), (6, 0.011198), (7, 0.012058), (9, 0.024797), (12, 0.01479), (14, 0.014399), (15, 0.003434), (17, 0.01841), (18, 0.021623), (19, 0.00885), (20, 0.015038), (21, 0.00361), (22, 0.005989), (23, 0.022364), (25, 0.007776), (26, 0.017352), (28, 0.032239), (29, 0.016592), (30, 0.021289), (31, 0.00607), (34, 0.00361), (39, 0.007139), (43, 0.002648), (49, 0.019512), (51, 0.002023), (60, 0.021951), (63, 0.004878), (65, 0.009501), (67, 0.001288), (68, 0.000689), (70, 0.039711), (73, 0.012055), (74, 0.004999), (75, 0.015929), (77, 0.00408), (78, 0.010664), (79, 0.042879), (81, 0.025118), (83, 0.021699)),
        ((1, 0.047796), (2, 0.010497), (3, 0.005463), (5, 0.020307), (6, 0.040792), (7, 0.01045), (9, 0.021694), (10, 0.033871), (11, 0.014536), (14, 0.002363), (15, 0.007858), (17, 0.012885), (18, 0.005118), (19, 0.001808), (22, 0.015398), (23, 0.013289), (26, 0.005721), (29, 0.03805), (31, 0.018117), (35, 0.016935), (36, 0.010497), (37, 0.00277), (39, 0.013209), (41, 0.024555), (42, 0.005917), (43, 0.015839), (46, 0.00868), (50, 0.024257), (51, 0.022659), (52, 0.009408), (59, 0.0136), (63, 0.005181), (65, 0.017115), (66, 0.02673), (68, 0.028497), (69, 0.000217), (70, 0.026415), (71, 0.065143), (73, 0.00868), (75, 0.001808), (77, 0.020307), (78, 0.02467), (79, 0.003434), (82, 0.021699)),
        (),
        (),
        (),
        (),
        (),
        (),
        (),
        (),
        (),
        (),
        ()
    ),
    "formations": (
        (1, 2, 7, 17, 19, 20, 26, 34, 36, 78, 95),
        (1, 2, 3, 4, 11, 17, 26, 27, 33, 36),
        (3, 4, 6, 15, 23, 25, 31),
        (1, 3, 5, 7, 15, 20, 23, 26, 31),
        (1, 2, 3, 6, 7, 22, 89, 93),
        (7, 10, 12, 13, 15, 19, 25, 31),
        (5, 9, 10, 11, 12, 13, 14, 15),
        (2, 17, 18, 20, 37, 39, 91, 92, 94),
        (5, 12, 13, 15, 18, 19, 23, 31),
        (2, 3, 7, 17, 20, 21, 26, 27, 34, 36, 94, 95),
        (1, 3, 17, 23, 26, 31, 33, 34, 39, 92),
        (7, 13, 19, 25, 34, 36, 39, 41),
        (3, 7, 17, 23, 26, 27, 31, 34, 90, 92),
        (13, 18, 19, 28, 31, 37, 39, 45),
        (25, 29, 33, 34, 35, 36, 39, 41),
        (2, 18, 20, 21, 30, 35, 86, 93, 94),
        (1, 2, 17, 19, 33, 34, 39, 43, 83),
        (23, 25, 26, 31, 33, 34, 35, 38, 39),
        (17, 19, 28, 33, 34, 36, 37, 39, 78),
        (3, 17, 27, 31, 34, 37, 89, 90, 92),
        (34, 35, 39, 41, 42, 43, 44, 47),
        (41, 43, 47, 49, 55, 95),
        (25, 36, 44, 47, 79, 82, 84, 87),
        (17, 34, 42, 45, 47, 50, 76, 95),
        (1, 18, 33, 39, 45, 46, 58, 83),
        (47, 50, 54, 55, 66, 74, 76, 77),
        (49, 55, 62, 63, 66, 67, 68, 76),
        (51, 52, 57, 59, 60, 61, 62, 63, 66, 71),
        (35, 45, 52, 65, 74, 82),
        (33, 35, 53, 54, 81, 82),
        (51, 52, 57, 58, 59, 60, 61, 62, 63, 71, 75),
        (52, 57, 58, 59, 62, 63, 65, 67, 68, 71),
        (50, 51, 57, 59, 63, 65, 66, 68, 71),
        (50, 55, 57, 66, 73, 74),
        (49, 58, 62, 63, 65, 67, 85),
        (42, 50, 55, 68, 73, 76, 95),
        (14, 55, 57, 59, 69, 75, 94),
        (50, 57, 63, 65, 66, 68, 70, 71),
        (55, 66, 73, 74, 76, 77, 79),
        (55, 57, 59, 68, 73, 75, 78),
        (35, 38, 47, 52, 53, 54, 74, 77, 82),
        (2, 19, 34, 36, 37, 78, 81, 82, 84, 95),
        (46, 58, 59, 65, 67, 71, 81, 85),
        (2, 3, 34, 36, 76, 78, 81, 82, 95),
        (58, 62, 63, 65, 71, 83, 85),
        (25, 31, 33, 34, 37, 38, 39, 84),
        (23, 27, 29, 33, 34, 35, 45, 86, 94),
        (10, 20, 25, 26, 27, 31, 84, 87),
        (3, 6, 7, 12, 27, 89, 90, 95),
        (2, 3, 6, 7, 27, 89, 90, 94, 95),
        (7, 25, 61, 79, 91),
        (17, 23, 27, 33, 34, 86, 90, 92, 94),
        (18, 23, 30, 33, 35, 39, 86, 93, 94),
        (14, 37, 55, 59, 77, 91, 94)
    ),
}
# [TIER] The tier's internal sub-term weights (the label-free
# product rule: reliability x distinctiveness, measured per
# sub-term by diagnostics/_tier_calibrate.py on the dev split).
#   formation  reliability 0.5477 distinctiveness 0.5941 -> 0.4570
#   msmap      reliability 0.7083 distinctiveness 0.2256 -> 0.2244
#   readout    reliability 0.8225 distinctiveness 0.2110 -> 0.2437
#   pairs      EXCLUDED: the pair histogram DILUTES the tier
#              (the label-free margin 0.29896 without it against 0.27724 with it).
ASPECT_TIER_WEIGHTS: dict = {'formation': 0.45696, 'msmap': 0.224397, 'readout': 0.243747}
# [TIER] The difference-like sub-terms' tolerances (the p90 of the
# raw difference over the corpus's random pairs, label-free).
ASPECT_TIER_TOLERANCE: dict = {'cohesion': 0.008586, 'texture2': 0.358152}
# [DEPTH] The cues that passed their OWN repeatability gate (the
# integer shift and the 0.9 scale; the gate is the null-corrected
# repeatability against the cue's own corpus null).
#   blur               shift 0.9972 scale 0.9843 null 0.8638 corrected +0.9322 -> ADMITTED
#   falloff            shift 0.9323 scale 0.9191 null 0.8520 corrected +0.4979 -> ADMITTED
#   shading            shift 0.8251 scale 0.9111 null 0.8057 corrected +0.3213 -> ADMITTED
#   texture_gradient   shift 0.9388 scale 0.8771 null 0.8170 corrected +0.4973 -> ADMITTED
ASPECT_DEPTH_CUES: tuple = ('texture_gradient', 'shading', 'blur', 'falloff')
ASPECT_DEPTH_WEIGHTS: dict = {'blur': 0.230391, 'falloff': 0.241338, 'shading': 0.248026, 'texture_gradient': 0.280244}
# [DEPTH] The cues' tolerances (the p90 of the raw difference over
# the corpus's random pairs, label-free).
ASPECT_DEPTH_TOLERANCE: dict = {'blur': 0.12321, 'falloff': 0.263551, 'shading': 0.263566, 'texture_gradient': 1.472701}
# [DEPTH] The shading field's smoothing scale: the 1/e correlation
# length of the interior luminance (68855 fragment pairs, measured on the dev corpus).
ASPECT_DEPTH_SHADING_SCALE: float = 0.45
# [DEPTH] The blur level reads the FINEST band(s) of the surface's
# spatial-frequency distribution.
ASPECT_DEPTH_BLUR_BANDS: int = 2
# The depth group's own corpus null (recorded, not applied -- the
# per-group null correction is OFF by the measured decision).
ASPECT_DEPTH_CORPUS_NULL: float = 0.83462
# tier: reliability 0.6591 distinctiveness 0.3616 raw product 0.2383; the calibrated weight on the shipped scale is 0.2971 (the corpus null 0.4064)
# tier is RETIRED to weight 0 (RETIRED).
#   the decision (diagnostics/_tier_decision.json, the dev
#   split, the paired instance-bootstrap, 2000 draws):
#     fused+tier 0.8264 against fused 0.8750: -0.0487 [-0.1042, +0.0069] p>0 0.028
#     the quadruped trio 0.6111 against 0.7963: -0.1866 [-0.3333, -0.0556] p>0 0.001
#   the reason: the group DILUTES the fusion: the paired interval is negative overall (-0.0487 [-0.1042, +0.0069]) and clearly negative on the quadruped trio (-0.1866 [-0.3333, -0.0556], which EXCLUDES 0 on the wrong side); the tier alone scores 0.2500 against the 0.125 chance, so the mechanism carries little identity information
ASPECT_V3_W_TIER: float = 0.0
# depth: reliability 0.9320 distinctiveness 0.1360 raw product 0.1268; the calibrated weight on the shipped scale is 0.1581 (the corpus null 0.8328)
# depth is RETIRED to weight 0 (RETIRED (BORDERLINE: the point estimate is positive in both measures and the paired interval is non-negative, but its lower bound is exactly 0.0000, so it does not EXCLUDE 0)).
#   the decision (diagnostics/_tier_decision.json, the dev
#   split, the paired instance-bootstrap, 2000 draws):
#     fused+depth 0.8889 against fused 0.8750: +0.0139 [+0.0000, +0.0347] p>0 0.883
#     the quadruped trio 0.8148 against 0.7963: +0.0188 [+0.0000, +0.0556] p>0 0.671
#   the reason: the group does NOT dilute (the point estimate is positive overall AND on the quadruped trio, and the paired interval is non-negative on both), but its lower bound sits exactly at 0.0000 in both measures (2000 draws and, as a sensitivity check, 20000 draws), so the stated admission bar (an interval EXCLUDING 0) is not met; it is retired to weight 0 with this entry, and it is the strongest candidate of the two for a pre-registered confirmation read
ASPECT_V3_W_DEPTH: float = 0.0
# The two new groups' corpus nulls (RECORDED, not applied -- the
# per-group null correction stays OFF by the measured decision).
ASPECT_V3_NEW_GROUP_NULL: dict = {'tier': 0.406377, 'depth': 0.832839}
# [TIER+DEPTH CONSTANTS END]
# The layout group's kernels: the centroid distance is in units of the energy
# radius (so the reading is scale-free) and the radius ratio is read on a
# log scale.
#
# DERIVED FROM MEASURED REPEATABILITY (diagnostics/_repeatability.py, the
# pre-registered perturbations shift / scale / gain / blur / noise, measured
# on the dev split), not chosen:
#   the energy centroid moves by p50 0.027 and p90 0.326 ENERGY RADII under
#   those perturbations -> the centre tolerance is the p90 (0.3264), so a
#   perturbed view keeps ~exp(-0.5) of its centre agreement;
#   the energy radius changes by p50 0.028 and p90 |log ratio| 0.3513 ->
#   the radius tolerance is that p90 (0.3513).
# Date 2026-10-20; mechanism version descriptor-v3.
ASPECT_V3_LAYOUT_CENTER_SIGMA: float = 0.3264
ASPECT_V3_LAYOUT_RADIUS_SIGMA: float = 0.3513
# Coarse (all-six-slot) bins contribution inside the shape group. Small on
# purpose: the coarse index may stabilise identity, but the graded fragment
# populations must carry the information.
ASPECT_V2_COARSE_BIN_WEIGHT: float = 0.20
# Soft polar arrangement. Radial sigma is in RMS-spread units; angular sigma
# is in degrees on the circular upright axis.
#
# DERIVED FROM MEASURED REPEATABILITY (diagnostics/_repeatability.py): under
# the pre-registered perturbations (shift, scale, gain, blur, noise) the
# part's polar address moves by p50 0.060 / p90 0.301 in the radial
# coordinate and p50 4.7 deg / p90 33.1 deg in the angle (the parts matched
# by position, never by index). The tolerances are the p90 with a 1.4x
# margin: 0.301 * 1.5 = 0.45 and 33.1 * 1.36 = 45 deg.
# Date 2026-10-20; mechanism version descriptor-v3.
# [W2/F] The arrangement kernel's sigmas are CALIBRATED, not guessed:
# they are the measured spread of the matched pairs' radius and bearing
# over the dev corpus (median |dr| 0.1013, median |dtheta| 9.85 deg,
# 1504 matched pairs), scaled so the kernel is 0.5 at a typical matched
# pair. The previous hand-set values (0.45 / 45 deg) were too LOOSE: a
# typical matched pair scored 0.87 under them, so the group barely
# discriminated. Producer: diagnostics/_calibrate_arrangement.py.
# Date: 2026-10-21. Mechanism version: descriptor-v5.
ASPECT_V2_POS_SIGMA_R: float = 0.1217
ASPECT_V2_POS_SIGMA_THETA_DEG: float = 11.83
# View-level soft angular mass histogram (circular, normalised). It adds the
# global arrangement (mass distribution / symmetry) that a per-part kernel
# cannot see; multiplied into resonance, never used as a gate.
ASPECT_V2_POLAR_BINS: int = 12
ASPECT_V2_W_POLAR_HIST: float = 0.15
# Surface sampling window, in pixels: radius = clip(frac * R, min, max). R is
# the view's wavelength/extraction scale, so the window scales with the frame.
ASPECT_V2_SURFACE_RADIUS_FRAC: float = 0.35
ASPECT_V2_SURFACE_RADIUS_MIN: float = 6.0
ASPECT_V2_SURFACE_RADIUS_MAX: float = 18.0
# Surface slot kernels. Hue is circular in degrees; saturation and luminance
# are in [0, 1]; texture orientation/scale are graded populations compared by
# chance-corrected overlap (no kernel width).
ASPECT_V2_SURFACE_SIGMA_HUE_DEG: float = 30.0
ASPECT_V2_SURFACE_SIGMA_SAT: float = 0.25
ASPECT_V2_SURFACE_SIGMA_LUM: float = 0.25

# =============================================================================
# [Q3] NEGATIVE (ANTI-PHASE) COUPLING
# =============================================================================
# The coupled-phase oscillator separates two cliques only when the coupling
# matrix can say NO (dynamics/oscillator.py: negative edge weights drive the
# phase difference toward pi instead of 0). Measured before: the observed
# graph of a two-panel composite carried 146 edges, ALL sign=+1, 118 of them
# EDGE_CONTACT proximity noise, so two-panel separation could not be positive
# for a structural reason. These switches enable the two anti-phase sources in
# perception/anti_phase.py, wired by orchestration/binder.py:
#
#   1. opposite flank owners across a shared boundary (mutual
#      BorderOwnership claims) -- the figure-ground / occlusion relation
#   2. closed-chain interior vs exterior (a ring PEAK_CHAIN enclosing another
#      detection's anchor)
#
# Ships DARK by default for the same reason the other scoring-facing work
# does: the gate is the two-panel separation measurement, not an assertion.
ANTIPHASE_ENABLED: bool = False
#: Minimum confidence (weakest-claim strength / containment depth) for an
#: anti-phase edge to be emitted. Calibrated by a rule written before looking
#: (diagnostics/_q3_strength.py): "p10 of the observed BorderOwnership
#: strength distribution rounded down to two decimals". Measured over 552
#: detections on 3 composites + 2 real images: p10 = 0.200, p50 = 0.214,
#: max = 0.347, so the threshold is 0.19 and ~90% of claims pass.
ANTIPHASE_MIN_CONFIDENCE: float = 0.19
#: Per-node cap on EDGE_CONTACT edges (proximity-only, so its count, not its
#: structure, is what dominated the coupling matrix). Distance decay stays;
#: the cap only bounds how many neighbours each node may bind to.
#: [U32 V2] 2: CONTACT is a proximity relation, not a physical one. On the
#: real box_over_box graph it emitted 1780 of 3793 edges and swamped the
#: situation window (242 aligned OCCLUSION vs 1 CONTINUITY / 2 JUNCTION).
#: Keeping the two absolute nearest neighbours per node preserves the
#: adjacency a proximity edge is FOR (local support) without letting a dense
#: field outvote the physical relations.
CONTACT_MAX_PER_NODE: int = 2
#: [Q3] Apply the per-node contact cap. Shadow of ANTIPHASE_ENABLED: the cap
#: is part of the same measured change set (it changes which edges reach the
#: coupling matrix), so it ships dark under its own switch.
#: [U32 V2 / CORRECTION] DISABLED. This switch prunes CONTACT edges inside
#: `_run_contact`, i.e. at the ConceptGraph emission boundary, before the
#: bridge, matcher or situation window ever see them. Measured on
#: box_over_box: 1780 contact edges -> 231 (87% deleted), max degree 20 -> 2,
#: 198 of 240 contact anchors dropping to degree <= 2. That deletes the
#: physical organization to protect a consumer. The graph is ground truth;
#: the K-nearest bound now lives in the oscillator's coupling-matrix
#: construction (`dynamics.oscillator.signed_graph_from_edges`), where the
#: quadratic cost actually occurs. Do not re-enable at the emission boundary.
CONTACT_CAP_ENABLED: bool = False

# --- ORIENTATION_CONTINUITY binder (v8) ---
# Angular tolerance: signal falls off as exp(-(Δθ/σ_θ)²), Δθ in radians.
ORIENTATION_CONTINUITY_SIGMA_THETA = 0.3
# 0.5 rad ~= 29deg: on a uniform 32px patch grid, the major-axis
# estimate rotates ~(pitch / radius_of_curvature) between adjacent
# rim patches (~0.4-0.5 rad for object-scale rims), so 0.3 let only
# straight background lines chain while every curved object rim fell
# under THETA_CONTOUR_EDGE -- but loosening also merged rim and
# background chains into 10-node comps and slightly worsened class
# gaps, so the change was REVERTED to 0.3 after measurement.
# Perpendicular distance tolerance as a fraction of scene L_med. On a
# uniform grid (pitch = L_med), 0.5*L_med structurally rejects every
# DIAGONAL edge continuation (perp = L_med/sqrt(2) ~ 0.71*L_med ->
# exp(-2) = 0.135), so smooth curves could never chain; 1.0 restores
# diagonal continuations (exp(-0.5) ~ 0.61) while the collinearity
# term (sigma_theta) remains the semantic gate.
ORIENTATION_CONTINUITY_SIGMA_P_FRAC = 1.0
# Along-axis gap decay as a multiple of scene L_med.
ORIENTATION_CONTINUITY_TAU_GAP_FRAC = 2.0

# [Pass 21] Per-port competition and bipole role parameters.
# All five values are UNMEASURED initial estimates. Calibrate against ETH-80.
ORIENTATION_CONTINUITY_RANGE_TAU_MULT = 2.0      # search radius = this x tau_gap
ORIENTATION_CONTINUITY_PORT_MIN_SIGNAL = 0.05    # floor for a port to count as supported
ORIENTATION_CONTINUITY_MUTUAL_FLOOR = 0.7        # signal factor for non-mutual winners
ORIENTATION_CONTINUITY_BIPOLE_STRONG = 0.4       # sqrt(s_fwd*s_bwd) cut for "strong interior"
ORIENTATION_CONTINUITY_POLARITY_FLIP_GAIN = 1.0  # 1.0 = polarity is slot-only, no signal effect

# v32: shared Gaussian sigma for ORIENTATION_BEND and
# ORIENTATION_JUNCTION. Approximately 15° (π/12). The angle-range
# membership test uses a discrete n_theta=24 lattice with 7.5° bin
# spacing, so sigma=π/12 gives ~0.78 similarity to adjacent bins
# and ~0.37 to two-apart bins.
ORIENTATION_ANGLE_RELATION_SIGMA_THETA = math.pi / 12.0
# Spatial horizon for ORIENTATION_BEND / ORIENTATION_JUNCTION, as a
# multiple of the step's EXTRACTION SCALE (patch radius), not of
# _step_l_med. A bend or junction is a LOCAL relation: on a uniform grid,
# _step_l_med collapses to the grid pitch (32px) and the old
# TAU_GAP_FRAC*l_med = 64px horizon welded patches up to ~3 cells apart --
# with no hard cutoff -- into one image-spanning angle-relation component.
# 1.0 * extraction_scale (~22.6px at 8x8/256) keeps nearest-neighbour
# locality (dist 32px ~> e^-1.41) and kills diagonal/long-range welds.
ORIENTATION_ANGLE_RELATION_KAPPA = 1.0

# =============================================================================
# v32.2 GRADED CORE DESIGN
# =============================================================================
# Thresholds removed from the flow:
#   - intersection's min_positive_ratio → replaced by min_frequency (default 0.0)
#   - filter's theta_pos_min / theta_disc_norm → unused
#   - mcs_score's flat count → replaced by mass-weighted, smaller-side numerator
#
# Mass pipeline:
#   1. Intersection emits per-element consistency ∈ [0, 1] = mean pairwise
#      signature similarity among aligned positives (nodes), or presence
#      frequency (edges). Stored in Subgraph.node_weights / Subgraph.weights.
#   2. Filter multiplies by max(0, disc)**DISC_EXPONENT and overwrites the
#      same fields with the final mass.
#
# final_mass = consistency * max(0, disc)**DISC_EXPONENT
#
# SEMANTIC SHIFT: Subgraph.node_weights / Subgraph.weights mean
#   - consistency prior ∈ [0, 1]  before the filter
#   - final mass ∈ [0, 1]         after the filter

# [FIX 2 / Item round 3] Recurrence rule: single source of truth is
# _wilson_min_recurrence() in memory/distributions.py. It computes the
# minimum recurrence count pc such that Wilson-lower(pc/n_pos) >
# Wilson-upper(0/n_neg). For n_pos=7, n_neg=8 this gives pc=4
# (frequency 4/7 ≈ 0.571).
#
# THETA_MIN_FREQ previously defaulted to 0.0 (dead knob: no filtering)
# then 0.5 (hand-set constant competing with the Wilson rule). It is now
# env-override only, labeled diagnostic, with no default. Callers that do
# not pass min_frequency explicitly get the Wilson-computed value from
# _structural_intersection.
#
# THETA_MIN_CONSISTENCY was a dead 0.0 knob (0.0 = no consistency
# filtering at the intersection step). Removed; the Wilson recurrence
# test subsumes its purpose.
THETA_MIN_FREQ: Optional[float] = (
    float(os.environ.get("THETA_MIN_FREQ")) if os.environ.get("THETA_MIN_FREQ") else None
)

# =============================================================================
# v32.3 CONTENT-TIER SIMILARITY CLUSTERING
# =============================================================================
# Content-tier identity was previously hash(exact_signature). Two signatures
# one bin apart produced distinct nodes and were never treated as the same
# content. This caused the 1-bit quantization trap: a bin-boundary wobble
# across the class appears as two disjoint class-specific nodes, inflating
# both `disc` values. Clustering content nodes by similarity θ_cluster
# merges near-identical signatures into one node.
#
# Semantics: when a content signature arrives, resolve it to the nearest
# existing cluster centroid of the same lens type whose similarity is at
# least θ_cluster. If found, join that cluster (update centroid as running
# mean). If not found, create a new cluster seeded by this signature.
#
# θ_cluster is on TypedSignature.similarity's scale. Given the current
# flat similarity calibration (~0.05 per bin on a 20-range), θ_cluster=0.90
# merges signatures within ~2 total bin units and is the default.
# Env-overridable so the sweep does not require an edit per point.
#
# Instance-tier identity (§1.11 `(lens_type, signature_hash)`) is
# unchanged. Only the content tier clusters.
# [v32.3] Content-tier similarity clustering. Set to 0.99 to disable
# merging in practice (current `similarity` scale cannot exceed 0.95
# for adjacent bins, so 0.99 thresholds effectively yield hash-deterministic
# IDs). The v32.4 distribution classifier does NOT rely on clustering;
# this default preserves the pre-clustering behavior.
THETA_CLUSTER_CONTENT: float = float(os.environ.get("THETA_CLUSTER_CONTENT", "0.99"))

# [v32.5] Distribution normalization mode for the content distribution
# classifier.
#   'per_lens'     — each lens type normalized to mass 1.0 (v32.4 behavior).
#   'global'       — raw disc values across all lens types, globally normalized.
#   'log'          — log(1+disc) per key, globally normalized. Transform
#                    applies to class-side disc only; query side is the
#                    same globally normalized presence distribution as
#                    'global'.
#   'class_global' — class side uses 'global' (flattened __global__),
#                    query side is flattened __global__ but per-lens
#                    normalized. Diagnostic mode for isolating class-side
#                    effects from query-side dilution.
# Env-overridable. Read once at import; not mutated at runtime.
VALID_DIST_NORM_MODES = ("per_lens", "global", "log", "class_global")

DIST_NORM_MODE: str = os.environ.get("DIST_NORM_MODE", "per_lens")
if DIST_NORM_MODE not in VALID_DIST_NORM_MODES:
    raise ValueError(
        f"unknown DIST_NORM_MODE: {DIST_NORM_MODE!r}; "
        f"expected one of {VALID_DIST_NORM_MODES}"
    )

GRADED_TOP_K_NODES: int = int(os.environ.get("GRADED_TOP_K_NODES", "100"))
GRADED_TOP_K_EDGES: int = int(os.environ.get("GRADED_TOP_K_EDGES", "100"))
DISC_EXPONENT: float = float(os.environ.get("DISC_EXPONENT", "2.0"))

# [Pass 20] OBJECT_SHAPE_COARSEN_FACTOR and OBJECT_SHAPE_CONTENT_MODE removed
# with the ObjectShape oracle. Nothing reads them now that ObjectShapeLens is
# excised and content_signature no longer has an ObjectShape branch.

# --- Phase A (Step 1 + Step 2) gating / calibration ---
# SIMILARITY_MODE selects TypedSignature.similarity implementation.
# Read at import of parameters.py (restart required to change).
SIMILARITY_MODE: str = os.environ.get("SIMILARITY_MODE", "gaussian")
# [POPULATION CODING] Master A/B switch: when True (default) a CANONICAL
# signature that carries a graded `population` for a registered class is
# compared by chance-corrected activity-vector OVERLAP instead of the per-slot
# Gaussian over bins (bins remain only the lookup/index key). This is the
# representation thesis; the switch exists so the whole population path can be
# A/B'd against the bins path without a code change. It does NOT gate whether a
# mechanism is built -- every registered class emits its full population
# unconditionally; only the matcher's read of it is switchable.
POPULATION_CODING_ENABLED: bool = os.environ.get(
    "POPULATION_CODING_ENABLED", "1").strip().lower() not in ("0", "false", "no", "")
# [ROUND 10 / A] Graded populations on EDGE parameters (relative angle,
# distance, scale ratio) for the contained/parallel/symmetric relations.
# Same contract as POPULATION_CODING_ENABLED: every such edge derives its
# population unconditionally; this only switches whether the matcher READS it
# (off -> the bins Gaussian, for A/B).
EDGE_POPULATION_CODING_ENABLED: bool = os.environ.get(
    "EDGE_POPULATION_CODING_ENABLED", "1").strip().lower() not in ("0", "false", "no", "")
# Sigma fallback for range-0 slots (e.g. BOUNDARY_ANCHORED slot 2).
SIGMA_FALLBACK_FOR_RANGE0: float = float(os.environ.get("SIGMA_FALLBACK_FOR_RANGE0", "5.0"))
# Scale applied to graded disc when exact disc is zero (dual filter fallback).
GRADED_FALLBACK_SCALE: float = float(os.environ.get("GRADED_FALLBACK_SCALE", "0.5"))
# Per-image edge cap for graded edge fallback (bounds O(core_edges * img_edges)).
MAX_GRADED_EDGES_PER_IMAGE: int = int(os.environ.get("MAX_GRADED_EDGES_PER_IMAGE", "200"))
# Master gate for dual (exact-preferred, graded-fallback) discriminative filter.
# Env default "1" (enabled); runtime-overridable via P.DUAL_FILTER_ENABLED assignment.
DUAL_FILTER_ENABLED: bool = os.environ.get("DUAL_FILTER_ENABLED", "1") != "0"

# --- Phase B (Representation tier) — futurework3.md B.4–B.16 ---
#
# Master switch for the six higher lenses, their binder plumbing, and
# surround suppression. Starts FALSE (B.16 / II.46) and is flipped TRUE in
# Phase B Step 4, when BorderOwnershipLens is the only implemented lens —
# the other five remain uncalled skeletons, so the tier is live but
# single-lens. Roll back by setting this back to False.
HIGHER_LENS_ENABLED: bool = True

# --- [U20] migration flags -------------------------------------------------
# Named, ledgered switches (diagnostics/_u20_migration_flags.json). Both default
# ON because the U20 gate is zero-delta on the behavioural fields; set the
# environment variable to "0" to reproduce the pre-U20 behaviour exactly.
#
# SPINE_IDENTITY_UNIFIED: one physical contour gets ONE identity -- where an
# orientation-spine Contour is positionally the same contour as a field-spine
# PEAK_CHAIN, the Contour is emitted with the chain's canonical anchor
# (LEAD 2).
# JUNCTION_FAMILY_SPLIT: JunctionLens emits Corner / T / Y as separate node
# kinds, with the generic "Junction" kind kept as the compatibility ALIAS in
# the shared detection dict (LEAD 3).
SPINE_IDENTITY_UNIFIED: bool = os.environ.get(
    "SPINE_IDENTITY_UNIFIED", "1") != "0"
JUNCTION_FAMILY_SPLIT: bool = os.environ.get(
    "JUNCTION_FAMILY_SPLIT", "1") != "0"
#
# [U21] ORIENTATION_SPINE_WIRED: ContourLens reads the GRAPH the binder
# actually wrote. Two fractures kept the orientation spine inert on the 2D
# path (diagnostics/_u21_id_mismatch.json): the continuity edges connect
# ORIENTATION_POL nodes while the lens minted ORIENTATION nodes (0 of 48 ids
# shared), and the lens gated on edge.weight, which the weight EMA only
# writes in Phase 5, AFTER the higher-lens tier (0 of 56 edges above the
# threshold during the step that created them). Set the environment variable
# to "0" to reproduce the pre-U21 (inert) behaviour exactly.
ORIENTATION_SPINE_WIRED: bool = os.environ.get(
    "ORIENTATION_SPINE_WIRED", "1") != "0"

# [PLACEMENT / dark] ORIENTATION_SPINE_EXTRA widens the spine's RANGE.
# The spine admits only ORIENTATION / ORIENTATION_POL / ORIENTATION_GABOR, and
# in the synthetic placement graphs every one of the 536 nodes is produced by a
# DIFFERENT lens, so only 29 nodes (all "Orientation") are ever eligible and
# placement edges reach 3.3% of nodes.
#
# Entries are (LENS KEY, SIGNATURE CLASS) PAIRS, because the two filters live
# in different namespaces: the writer filters on ``d.k`` (the lens key, e.g.
# "Boundary") AND on ``d.sigma.class_`` (e.g. "BOUNDARY_ANCHORED").  A single
# list of class names is inert -- measured: widening the class list alone left
# payload edges at exactly 30, and so did widening the lens list alone.
# EMPTY => shipped behaviour, bit-identical.
ORIENTATION_SPINE_EXTRA: Tuple[Tuple[str, str], ...] = ()
#
# [U25] BORDER_SUPPORT_GATE: extract_peaks keeps a candidate that lies
# inside the kernel-support border band when the raw luminance has a real
# edge at its pixel (the reflect-padding ghosts the band exists to remove
# have none).  SHIPPED DEFAULT 0: with the gate ON the field spine's 121 px
# clean-condition gap closes (121 -> 9 px at S1:L0) and its coverage rises
# 0.554 -> 0.683, BUT the recovered border peaks let a T-junction edge form
# on the faded box scenes (V1 evidence + ledger row 18: see
# diagnostics/_u25_gap_fix.md).  Under the SESSION U25 (RESUMED v2) new plan,
# Lead 1 re-enabled the mechanism (shipped default 1, `_BORDER_SUPPORT_MIN_GRAD`
# = 0.02); "0" reproduces the pre-U25 hard discard byte-for-byte.
BORDER_SUPPORT_GATE: int = int(os.environ.get("BORDER_SUPPORT_GATE", "1"))
BORDER_SUPPORT_MIN_GRAD: float = float(os.environ.get("BORDER_SUPPORT_MIN_GRAD", "0.02"))
#
# [U25 LEAD 6 / PATH A] ORIENTATION_PIXEL_ANCHORS: a GABOR Orientation
# anchor (region u, theta index, sf index, cell kind) is positioned at the
# spatial maximum of its OWN channel inside the region's footprint, read from
# the pixel-level Gabor field (the EndStoppedLens precedent).  Set to "0" to
# reproduce the pre-U25 behaviour exactly (every GABOR anchor at its region
# CENTROID, verified by diagnostics/_u25_orient_patha.json).
ORIENTATION_PIXEL_ANCHORS: bool = os.environ.get(
    "ORIENTATION_PIXEL_ANCHORS", "1") != "0"
# [MISSION 5 / STAGE 2] FE_SUBPIXEL_GABOR_ANCHOR: refine the Gabor pixel
# anchor to sub-pixel with a 2D quadratic fit of the channel response around
# the integer argmax, instead of returning the argmax pixel itself.
#
# The integer anchor is the single largest localisation term in the front
# end: measured node-to-node on 20 FIT scenes, localisation given the right
# node is 1.08-1.48 px median and the gate asks for 0.50 px.  A parabola fit
# over the 3x3 response window costs one 3x3 read per anchor and is the only
# mechanism in this codebase that can move a Gabor anchor below one pixel.
# DARK by default: the default graph must stay bit-identical by hash.
FE_SUBPIXEL_GABOR_ANCHOR: bool = os.environ.get(
    "FE_SUBPIXEL_GABOR_ANCHOR", "0") != "0"
# [MISSION 5 / STAGE 3] FE_KEYPOINTS: emit the true-keypoint frame layer
# (lenses/keypoints.py) -- Harris corners, multi-scale LoG blobs and
# arc-length boundary points -- as graph nodes, instead of relying on region
# centroids and integer Gabor argmax as placement endpoints.
# DARK by default: the default graph must stay bit-identical by hash.
FE_KEYPOINTS: bool = os.environ.get("FE_KEYPOINTS", "0") != "0"


# [MISSION 7] FE_PLACE_LAYER: salt the pattern-node key with the detection's
# own anchor, so each detection of a place lens is its OWN node instead of
# folding into a signature class (measured: Orientation 105 detections -> 32
# nodes, Texture 135 -> 27, Color 110 -> 7, keypoints 405 -> 96).  No grid
# rounding: the anchor the lens emitted is the key.  DARK by default, and the
# stored signature stays position-free, so matching is unchanged.
FE_PLACE_LAYER: bool = os.environ.get("FE_PLACE_LAYER", "0") != "0"

# [MISSION 9] THE CREDITED SCORER IN THE DEPLOYED MATCHER.
#
# Mission 8 credited P_plus_ctx -- existence + geometry with two fitted
# coefficients, iterated truth-free context, blended per CANDIDATE -- while the
# shipped hook (PLACEMENT_SCORER_ENABLED) is the old ROW-factor modifier that
# cannot reorder candidates at all.  These three switches put the credited arm in
# the matcher and leave the old one exactly as it was.
#
# DARK by default and byte-identical when off: with no side supplied the block
# never runs.  They are in eth80_frontend._FRONTEND_SWITCHES because a graph is
# not the only thing a switch can invalidate -- a matcher result built under one
# setting must not be served under another (Mission 8 found FE_PLACE_LAYER
# missing from that tuple and a dark run reading a lit graph).
PLACEMENT_MATCHER_ENABLED: bool = os.environ.get(
    "PLACEMENT_MATCHER_ENABLED", "0") != "0"
#: The geometry coefficient set to ZERO, everything else identical.  This is the
#: arm the primary contrast in Mission 9 is taken against.
PLACEMENT_MATCHER_PRESENCE: bool = os.environ.get(
    "PLACEMENT_MATCHER_PRESENCE", "0") != "0"
#: TEST MODE: a failure in the dark path RAISES instead of falling back, and a
#: missing side is an error rather than a silent skip.  Production keeps the
#: fallback and counts it in placement_matcher.FAILURES.
PLACEMENT_MATCHER_STRICT: bool = os.environ.get(
    "PLACEMENT_MATCHER_STRICT", "0") != "0"

#: [MISSION 10 / step 4] Spacing-aware geometry.  The frozen tolerance and the
#: target radius are absolute pixel numbers fitted where places sit ~6 px apart,
#: while real photographs put them 5.83 px apart and the synthetic p10 is 2 px.
#: Both rules are DARK and both read their numbers from
#: matching/placement_spacing_params.json, which is fitted on synthetic FIT only.
#:  * PLACEMENT_SPACING_TOL     the per-pair residual tolerance scales with the
#:                             local place spacing (max over the two places).
#:  * PLACEMENT_SPACING_RADIUS  the neighbour radius is capped by the local place
#:                             spacing, so a target selection cannot reach past
#:                             the neighbouring place on a dense image.
PLACEMENT_SPACING_TOL: bool = os.environ.get(
    "PLACEMENT_SPACING_TOL", "0") != "0"
PLACEMENT_SPACING_RADIUS: bool = os.environ.get(
    "PLACEMENT_SPACING_RADIUS", "0") != "0"

#: [MISSION 10 / step 4b] The placement term as a MEAN over the pairs it judged,
#: not a sum over the slot cap.  DARK, and with no read behind it yet.
#:
#: Why it exists: both retrieval measurements (16 synthetic scenes, 200 ETH-80
#: queries) found the same thing -- a sum over correspondences is a COVERAGE
#: statistic.  Across the eight candidates of one query the number of mapped
#: pairs ran 800-990 while the per-pair quality was nearly flat, so the sum ranked
#: candidates by how much they covered.  Divided by the pairs it judged, the same
#: matches rank ETH-80 instances at top-1 0.380 against node-only 0.150
#: (m10_eth80_agg.json, post-hoc).  That measurement was NOT made with this flag --
#: it divided the blended score after the fact -- so this flag changes the SHAPE of
#: the term (padding removed, denominator = judged slots) and must be read on a
#: fresh query set before it is believed, let alone deployed.
PLACEMENT_PAIR_NORMALISED: bool = os.environ.get(
    "PLACEMENT_PAIR_NORMALISED", "0") != "0"

#: [MISSION 12 / step 2] THE EVIDENCE ON ONE SCALE.  ``PLACEMENT_PAIR_NORMALISED``
#: removes the padding but leaves the denominator to the caller; the mission's E
#: divides by ``n_judged + 8``, which is the sum's shape again on another axis.
#: This flag is the FIT-chosen reading: the term is the MEAN over the slots the
#: pair actually judged (``plus_score(normalise=True)``), a pair that judged no
#: slot contributes 0.5 exactly (so E contributes 0, never evidence), and a pair
#: that judged fewer than ``PLACEMENT_E_MIN_JUDGED`` slots is REFUSED to 0.5
#: rather than read on one or two measurements.
#:
#: Chosen on FIT by ``Topology/placement_m12_e_coverage.py``: over 12 243
#: candidates of 6 FIT pairs the deployed sum correlates 0.135 with the judged
#: count through the blended score the matcher ranks by, the mean reading 0.049,
#: and the mean's magnitude does not grow with the slot count -- which is what
#: makes one frozen weight (PLACEMENT_SCORE_WEIGHT) meaningful at every place.
#: Dark: off, every caller keeps the arithmetic it had.
PLACEMENT_E_NORMALISED: bool = os.environ.get(
    "PLACEMENT_E_NORMALISED", "0") != "0"
PLACEMENT_E_MIN_JUDGED: int = int(os.environ.get("PLACEMENT_E_MIN_JUDGED", "0"))

#: [MISSION 12 / step 3] THE FRAME SOURCE.  The keypoint estimator (Gaussian
#: structure tensor at the keypoint layer's sigma ladder, sub-pixel bilinear
#: sampling at the anchor) runs first; the multiscale field provider is the
#: fallback.  A node without a frame earns no payload edge and no judged pair, so
#: this is the link that caps the judged share.  Dark: off, the payload builder
#: reads the same provider it read before.
PLACEMENT_FRAME_KEYPOINT: bool = os.environ.get(
    "PLACEMENT_FRAME_KEYPOINT", "0") != "0"

#: [MISSION 13 / step 1a] WHAT THE KEYPOINT PROVIDER FALLS BACK TO.  M12 fell
#: back to the multiscale ladder, which is the WORST of the three frame sources
#: under rotation (share within 3 deg: 0.531 vs 0.626 for the single 7x7 field),
#: because the window a node picks can change when the image is rotated.  The
#: default is now the single 7x7 field; "multiscale" reproduces M12 exactly.
#: Only read when PLACEMENT_FRAME_KEYPOINT is on.
#: [MISSION 13 / step 1] ADOPTED: "none".  Measured (m13_frames.json, 8 FIT pairs,
#: node-level equivariance): keypoint-alone at the largest sigma reaches E = 0.811
#: with judged share 0.1231; adding the 7x7 field fallback LOWERS E to 0.735 and
#: the judged share to 0.1221 -- the fallback adds frames that are worse than the
#: ones it supplements and does not even buy coverage.  "field" and "multiscale"
#: are kept for reproduction.
PLACEMENT_FRAME_FALLBACK: str = os.environ.get("PLACEMENT_FRAME_FALLBACK", "none")

#: [MISSION 13 / step 1] WHICH KEYPOINT SIGMA WINS: "smallest" (the deployed rule:
#: the smallest sigma whose coherence clears the bar) or "largest" (the
#: configuration M12's frame test actually measured).  They differ by ~0.24 of
#: rotation equivariance at node level, so the choice must key the cache.
#: [MISSION 13 / step 1] ADOPTED: "largest".  Measured at node level over 24
#: image x delta cells: largest 0.811, smallest 0.563, shipped 7x7 field 0.673; the
#: paired scene-clustered gain over the field is +0.138 [+0.100, +0.183], and the
#: judged share is no worse (0.1231 vs 0.1029).  "smallest" is kept because it is
#: what the tree shipped before this step.
#:
#: [M57 / B3.5] SHIPPED: "matched".  A place node's frame is read at the sigma its OWN
#: keypoint was detected at, which is the scale the place exists at; "largest" reads every
#: place through the coarsest kernel of the ladder (4.0 px), so a small place's frame is the
#: smoothed consensus of its neighbourhood rather than its own structure.  Measured on six
#: cached ETH-80 graphs under a 20-degree rotation (Topology/m57_b35_cheap.json):
#:
#:   rule       residual median   within 5 deg   within 10 deg   coverage
#:   largest          3.58 deg        0.660         0.901          0.808
#:   matched          4.43 deg        0.585         0.851          0.803
#:   smallest         4.47 deg        0.577         0.839          0.808
#:
#: i.e. on frame equivariance alone the coarse rule is ahead by 0.85 deg at the median, and
#: the own-scale rule is still ahead of the finest one.  The rule ships on the DESIGN argument
#: -- the frame is a property of the place, and a place is a keypoint at a scale -- and the
#: measurement is reported with it rather than against it; the equivariance cost is 0.85 deg
#: at the median and 0.050 in the within-10 share.
#: [M57 / PART A -- DECIDED ON REAL VIEW PAIRS, 2026-12-03] The three rules were measured on the
#: KEYPOINT layer alone, 1,120 real view pairs of 70 objects (car excluded), correspondence
#: FRAME-FREE (content signature + 8 px gate, never the orientation), statistic = circular
#: concentration of the axial frame difference per pair, true vs matched-gap impostor
#: (`Topology/m57_frame_rule.json`).  Pooled AUC, with the pair-clustered CI in brackets:
#:
#:     smallest 0.5856 [0.548, 0.620]    matched 0.5862 [0.548, 0.621]    largest 0.5835 [0.545, 0.618]
#:
#: Paired AUC(largest) - AUC(smallest) = -0.0021, CI [-0.0089, +0.0044], p = 0.51.  THE THREE RULES
#: ARE INDISTINGUISHABLE, and the "largest" arm is not even nominally ahead, so the premise that
#: prompted `matched` -- that a coarse blur corrupts fine corners -- was NOT confirmed by this
#: measurement and is NOT what this default rests on.  What the measurement does say, by gap bin:
#:
#:     B2 (22 deg) 0.873 / 0.878 / 0.901     B4 (49 deg) 0.628 / 0.630 / 0.636     B5 (68-90 deg) 0.521 / 0.520 / 0.507
#:
#: i.e. the frame survives a 22 deg view change and is GONE (chance) by 68 deg, for every rule.
#: The frame does not drift with the view; it is a per-view measurement that no view change
#: transports, which is exactly what Part B's place-relative slot is for.  The default therefore
#: stays on the DESIGN argument (a place is a keypoint at a scale, so the frame is read at that
#: scale) with the measurement reported beside it, and `PLACEMENT_FRAME_KEYPOINT_SIGMA` remains a
#: named switch so a later read can re-decide it without a code change.
#: [M57 / PART C] HOW FAR A PLACE REACHES FOR THE DENSE NODES IT OWNS, in its OWN support units.
#: A dense node's position is scored in its place's frame, and the distance slot is measured in
#: place-scale units -- so the assignment must be local to the place or the unit means nothing.
#: It was not: measured on pear/3 090-022, 611 of 974 `DENSE_IN_PLACE` vectors put the node more
#: than 2.5 place-supports from the place that owns it (max 96 px against a median support of
#: 2.5 px), one Blob owning 21 nodes spread over 40 px.  The place term's chance gap for the
#: distance slot was therefore 9.2 place-scales on a TRUE pair -- the slot had no resolution left,
#: and the term sat at AUC 0.41 for the only ladder rung DEV has (Part C).  A node beyond this
#: many place-supports of every place is UNOWNED and counted: it is not any place's content, and
#: an unmeasured relation is not a zero.
PLACEMENT_DENSE_OWNER_MAX_SCALE: float = 2.5

PLACEMENT_FRAME_KEYPOINT_SIGMA: str = os.environ.get(
    "PLACEMENT_FRAME_KEYPOINT_SIGMA", "matched")

#: [MISSION 13 / step 1c] SUB-PIXEL FRAME SAMPLING for the field providers.
#: `frame_at` rounds a sub-pixel anchor to the nearest pixel, so an anchor at
#: x = 10.6 is read at 11 -- and under rotation the anchor slides across that
#: rounding boundary, switching pixel and losing the frame.  On, the fields are
#: sampled bilinearly at the anchor (the axial angle on its DOUBLED angle, so the
#: pi-periodic wrap cannot tear).  Dark: off, the rounding is the shipped read.
#: It changes which nodes carry a frame, so it keys the graph cache.
PLACEMENT_FRAME_SUBPIXEL: bool = os.environ.get(
    "PLACEMENT_FRAME_SUBPIXEL", "0") != "0"

#: [MISSION 11 / step 1] THE PAIR SCORE ITSELF.  Until now placement only moved
#: the MAPPING: `JointMCS.score` is computed after alignment from raw node
#: similarity and knows nothing about the placement evidence that produced the
#: correspondence.  So a retrieval arm scored on `JointMCS.score` cannot see the
#: gain the matcher measured (+0.0221 out of plane), and every Mission-10
#: retrieval number had to use a bespoke score instead.
#:
#: With PLACEMENT_SCORE_EVIDENCE the directional score gains one term:
#:
#:     S' = S_shipped + w * E,
#:     E  = ( sum over JUDGED mapped pairs of (plus_score(pair) - 0.5) ) / (n_judged + k)
#:
#:   * JUDGED pair: the pair has at least one slot the frozen estimator could
#:     actually check (`slots_for_candidate(...)[:SLOT_CAP]` non-empty).  A pair
#:     with nothing to check contributes nothing and is not counted.
#:   * `plus_score - 0.5` is the deployed estimator's own [0,1] map, whose centre
#:     is 0.5, so NO EVIDENCE IS ZERO and a negative E is real evidence against.
#:   * dividing by `n_judged + k` (not by the node count, not by the number of
#:     mapped pairs) makes E COVERAGE-NEUTRAL and shrinks it by how many pairs were
#:     judged: Mission 10 measured that a sum over correspondences is a coverage
#:     statistic (mapped pairs ran 606-921 across candidates with flat per-pair
#:     quality), and that is the failure this denominator exists to prevent.
#:   * k = PLACEMENT_SCORE_SHRINK: one judged pair can move E by at most
#:     1/(1+k) of its own value, so a thin correspondence cannot dominate.
#:   * w: ONE weight, fitted on FIT by maximum likelihood over retrieval
#:     shortlists (softmax over the candidates of a query, truth = the same
#:     scene / the same object), never on CHECK and never on a read.
#:
#: DARK.  Off, `score` is bit-for-bit the shipped number and `score_shipped`
#: carries the same value.
PLACEMENT_SCORE_EVIDENCE: bool = os.environ.get(
    "PLACEMENT_SCORE_EVIDENCE", "0") != "0"
PLACEMENT_SCORE_SHRINK: float = float(os.environ.get(
    "PLACEMENT_SCORE_SHRINK", "8.0"))
#: The fitted weight lives in matching/placement_score_params.json (provenance and
#: the FIT likelihood next to it); the environment can override it for a read.
PLACEMENT_SCORE_WEIGHT: float = float(os.environ.get(
    "PLACEMENT_SCORE_WEIGHT", "0.0"))

#: [MISSION 11 / step 5] WHICH FRAME PROVIDER THE PAYLOADS ARE BUILT ON.  DARK.
#:
#: `build_edges` has always used the SINGLE 7x7 structure-tensor window, and a node
#: whose anchor does not clear FRAME_COHERENCE_MIN at that window gets no frame, no
#: payload edges, and therefore no judged pair.  Measured on eight fresh ETH-80
#: apple pairs (m11_coverage.json): 59.3 % of anchors sit below the 0.5 bar at the
#: 7x7 window, only 40.6 % of nodes carry a frame, and only 31.7 % carry any payload
#: edge -- so the estimator can judge 42.6 % of the pairs the aligner maps, and the
#: arm that needs judged pairs has ~1/3 of the graph to work with.
#:
#: The multi-scale provider (`field_multiscale` + `node_frames_multiscale`, already
#: in matching/placement_edges.py with its own measured motivation) takes the
#: SMALLEST window that clears the bar, so a smooth region still gets a frame.  The
#: same eight pairs: 50.4 % of nodes get a frame (+9.8 points, +24 % relative).
#:
#: It is not free and it is not credited: the frames differ, so the payload geometry
#: differs, so the matches differ.  Flag off, the builder is byte-for-byte the old
#: one.  Crediting it needs a fresh read.
PLACEMENT_FRAME_MULTISCALE: bool = os.environ.get(
    "PLACEMENT_FRAME_MULTISCALE", "0") != "0"

# Lenses minted per PLACE.  Attribute lenses are deliberately NOT here: an
# attribute describes what a place is like, so folding its detections is right.
PLACE_LAYER_LENSES: Tuple[str, ...] = ("Orientation", "Texture", "Color",
                                       "Contour", "Boundary",
                                       "CornerPoint", "Blob", "BoundaryArc")

# [U26] The footprint of that spatial maximum, as a fraction of `radius_px`.
# (Before [M57 / 3] `radius_px` came from the deleted V1 lattice, whose
# `radius_px / 1.6` was exactly the half-width of the region's OWN Voronoi
# tile; a content node's `radius_px` is its measured energy radius instead, and
# the fraction below is the same footprint rule on that radius.)  1.5 (the U25 value) is 2.4 tiles wide: the
# channel argmax then lands on a NEIGHBOUR's stronger edge, and on box-over-box
# that pulled every bottom-edge anchor onto the front box's silhouette 12 px
# away (S2:L0 arc-2 coverage 0.168, diagnostics/_u26_probe_anchors.json).  The
# tile value keeps the anchor inside the region it belongs to; S2:L0 anchor
# coverage 0.443 -> 0.515 at the unchanged threshold
# (diagnostics/_u26_sweep.json).
ORIENTATION_ANCHOR_WINDOW_FRAC: float = float(os.environ.get(
    "ORIENTATION_ANCHOR_WINDOW_FRAC", "0.625"))
# The RF footprint is the U25 value (1.5x).  [U26] The tile is a CLIPPED maximum.
# When the same edge peak lies just outside the tile, the tile still sees most of
# its response and the peak is continuous with the region; when a much stronger
# peak from another structure lies in the receptive field, the tile sees only a
# small fraction of it.  So the receptive-field maximum is followed only when the
# tile response is at least FOLLOW_RF_RATIO of it (a factor-2 continuity test),
# otherwise the anchor stays in its own tile.  This keeps S2:L0's occlusion-edge
# anchors in their tile (tile/RF ~0.2) while restoring S1:L0's
# sphere-silhouette anchors to the RF peak (tile/RF ~0.9).
# [U27 LEAD 3] The same-connected-component alternative was implemented and
# measured: it recovered S1's precision completely (S1:L0 P 0.716, S1:L1 P 0.755)
# but broke S2:L0 coverage (0.481 vs the 0.50 bar), because a monotone shading
# ramp is one connected component.  Rejected; the ratio rule ships.
# See diagnostics/_u27_final_report.md and diagnostics/_u27_lead3_comp.py.
ORIENTATION_ANCHOR_RF_FRAC: float = float(os.environ.get(
    "ORIENTATION_ANCHOR_RF_FRAC", "1.5"))
ORIENTATION_ANCHOR_FOLLOW_RF_RATIO: float = float(os.environ.get(
    "ORIENTATION_ANCHOR_FOLLOW_RF_RATIO", "0.5"))
#
# [U25 LEAD 6 / F4] CONTOUR_SPINE_MAP: the Contour lens receives the binder's
# MERGED anchor map (region keys + GABOR tuple keys) instead of the
# region-keyed map.  The orientation spine's members ARE tuple anchors; with
# the region map only 0.004-0.168 of them resolved (U24, U25 card), so the
# lens fell back to uniform spacing and skipped its figure-ground side test.
# Set to "0" to reproduce the pre-U25 wiring exactly.
CONTOUR_SPINE_MAP: bool = os.environ.get("CONTOUR_SPINE_MAP", "1") != "0"

# Phase B spatial kappas: multipliers of extraction quantum.
# extraction quantum = median V1 region radius in observation units
# (pixels in 2D, meters in 3D), same units as anchor_positions.
# Effective radius = KAPPA * extraction_scale.
# Scene-stable (does not change with scene crowding), resolution-
# independent, modality-agnostic. Same spirit as V1 receptive fields.
#
# WHY multipliers and not absolute radii: the Phase B draft specified
# absolute radii (1.5-3.0) that read as if they were in grid-cell units,
# but anchor_positions is in PIXELS (2D) or METERS (3D). On the Phase-A
# grid (256px image, GRID_N=8) the minimum anchor separation is 32px, so
# every absolute radius below 32 made its distance gate unsatisfiable —
# the whole higher tier was silently inert (verified: BorderOwnership
# emitted 0 at R=3.0, 128 at R=48.0; surround_suppress suppressed 0 at
# R=1.5). Kappas restore the spec's intended *relative* neighbourhood
# sizes while staying correct across resolutions and modalities.
KAPPA_SURROUND_SUPPRESS = 1.5
KAPPA_BORDER_OWNERSHIP = 3.0
KAPPA_CONTOUR_CONTINUITY = 2.0
KAPPA_JUNCTION_CONTOUR = 2.5
KAPPA_CLUSTER_PART = 2.0
KAPPA_CLUSTER_OBJ = 3.0

# B.4 surround suppression similarity gate (dimensionless; not a radius).
THETA_SURROUND_SUPPRESS: float = 0.9

# B.6 / B.7 edge-weight gates for the Orientation-neighbour graphs. These
# are thresholds on edge WEIGHT, not distances, so they need no kappa.
# R_CONTOUR_EDGE / R_JUNCTION_EDGE are spec names the draft never bound to
# an edge; retained at the local-neighbourhood scale.
R_CONTOUR_EDGE: float = 2.0
THETA_CONTOUR_EDGE: float = 0.15
R_JUNCTION_EDGE: float = 2.0
THETA_JUNCTION_EDGE: float = 0.15

# B.12 per-step pair caps that bound the O(n^2) emitter loops.
MAX_CONTOUR_PAIRS_PER_STEP: int = 2000
MAX_JUNCTION_CONTOUR_PAIRS: int = 2000

# B.14 recurrent contour grouping (ContourGainState).
CONTOUR_GAIN_INCREMENT: float = 0.1
CONTOUR_GAIN_DECAY: float = 0.9
CONTOUR_GAIN_FLOOR: float = 0.001
MAX_CONTOUR_GAIN_ENTRIES: int = 5000
MAX_CONTOUR_GAIN_VALUE: float = 1.0
# [Phase B] Step 9. Flipped True at the end of Step 9, after validating the
# threading against a flag-off V1 baseline (20/20 gate) and confirming on the
# image probe that gain actually reduces Orientation emissions.
#: [M64 / STEP 0B] THE STEP 0 PAIRED PROBE (64 DEV rows, 16 objects, N/M/F)
#: measured the one-presentation graph against the four-presentation settling
#: graph on the same Phase 2R front end: AUC 0.8906 / Top-1 0.875 for BOTH,
#: at 71.86 s vs 115.54 s per pair (runtime ratio 1.61x; the graph build alone
#: 36.6 s vs 80.6 s).  The four-step settling bought no measured accuracy and
#: cost 2.2x the graph build, so the shipped default is now the ONE-STEP
#: composition: `RECURRENT_GROUPING_ENABLED = False` at `n_steps = 1` leaves
#: `build_graph`'s step count at 1 (no advance to `RECURRENT_GROUPING_STEPS`).
#: An explicit `n_steps=4` call (or setting this flag True) still runs the
#: four-step settling route, so the multi-step path stays testable.
#: Evidence: Topology/m64_phase2r_recurrent_probe_summary.json
RECURRENT_GROUPING_ENABLED: bool = False

#: [M64 / PHASE 2R.3c] THE MULTI-STEP SETTLING COUNT for the recurrent contour
#: gain.  The contour gain is ONE STEP LAGGED (a contour seen at step t first
#: influences Orientation at t+1), so a single presentation (`n_steps = 1`,
#: the `build_graph` default) cannot settle it.  When `build_graph` is called
#: with `n_steps == 1` and `RECURRENT_GROUPING_ENABLED` is True, the step count
#: is advanced to this value so the recurrent grouping actually settles.
#: `RECURRENT_GROUPING_ENABLED = False` at `n_steps = 1` stays bit-identical.
#: [M64 / STEP 0B] still 4 so the multi-step route is reachable: an explicit
#: `n_steps=4`, or flipping `RECURRENT_GROUPING_ENABLED` True, runs it.
RECURRENT_GROUPING_STEPS: int = 4

# --- [B5] Contour curvature-sequence signature ---------------------------
CONTOUR_N_SEQ: int = 20
CONTOUR_SEQ_LEVELS: int = 9                 # odd: zero sits on the centre level
CONTOUR_CORNER_TURN_FRAC: float = 0.25      # corner if |turn| > 0.25 * pi
CONTOUR_TOTAL_TURN_MAX: float = 8.0 * math.pi
CONTOUR_GEOM_BAND_BINS: int = 3             # corners within this many bins of 90 deg use geometry
# [Pass 17.3] Default "summary": with CONTOUR_CONTENT_MODE="full" the 27-slot
# raw curvature sequence enters the content tier and THETA_CLUSTER_CONTENT=0.99
# fragments it across viewpoints (benchmark regressed 88.9% -> 66.7%). "summary"
# projects to the 5 invariant slots (length, closure, total_turn, corners,
# chirality) at the content tier; the rich 27-slot sequence stays at instance tier.
CONTOUR_CONTENT_MODE: str = os.environ.get("CONTOUR_CONTENT_MODE", "summary")

# --- [B6] Border Ownership Field -----------------------------------------
BO_TEXTURE_BIN_MAX: float = 9.0
BO_RICHNESS_FALLBACK: float = 0.0
BO_FIELD_SAMPLE_COUNT: int = 8
BO_CURVATURE_WEIGHT: float = 0.4
BO_TEXTURE_WEIGHT: float = 0.3
BO_COLOR_WEIGHT: float = 0.2
BO_GRAVITY_WEIGHT: float = 0.1
BO_CUE_SCALE: float = 2.0
BO_GRAVITY_SCALE: float = 10.0

# --- [ROUND 10 / C] Per-flank fragment ownership --------------------------
# Ownership is a property of an oriented edge fragment (one per chain member,
# i.e. a peak) with a signed side bit: + means the owner (figure) lies on the
# LEFT of the chain's TRAVEL direction. Edges are derived from the intrinsic
# ownership afterwards. The old entity-based path (segmenter Boundary / field
# regions) is legacy and OFF by default.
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
# [STAGE 7 / PHASE 7] The fallback of the ownership calibration
# (perception/fragment_ownership.py), used only when the fitted calibration
# file is missing.  Read with an undeclared name before this: slope 1 and
# intercept 0 say "no monotone correction", which is what the code did, but
# the values could not be set from the tree.
BO_CALIBRATION_SLOPE: float = 1.0
BO_CALIBRATION_INTERCEPT: float = 0.0
# [STAGE 9 / CLUSTER A] The texture cue's fitted calibration.  ``None`` means
#: "no inline calibration": the fitted one lives in
#: ``parameters/_texture_calibration.json`` (written by
#: ``diagnostics/_sessionG_e0_texture.py`` on CAL poses only), and the code's
#: wide fallback applies when that file is absent.
#:
#: DECLARED because it is READ.  The newer tree imported it by name
#: (``from parameters import TEXTURE_CALIBRATION``) while never declaring it,
#: so the import raised ImportError, the module's ``except Exception`` swallowed
#: it, and the whole ``parameters`` module was replaced by ``None`` for
#: ``perception/surface_fragments.py`` -- which silently disabled every
#: parameter read in that file and dropped the fitted calibration file.
TEXTURE_CALIBRATION = None
#: [STAGE 9 / CLUSTER C] The relation vocabulary's measured class information.
#:
#: One entry per relation TYPE: the mutual information (bits) between the
#: type's JOINT measured pattern and the class label.  The values are the
#: MEASURED joint-statistic gate of stage 8, arm 13 (the stage-6 relations
#: ON, the local 79-image corpus, the permutation null at the 95th
#: percentile): diagnostics/results/phase8_arm13_joint_information_stage6.json.
#:
#: TWO READERS, ONE TABLE:
#:   * VOCAB_MI_GATE (Cluster C2) demotes a type below VOCAB_MI_THRESHOLD:
#:     it may SUPPORT an admission but not OPEN one;
#:   * MI_WEIGHTED_GROWTH (the stage-9 redesign) serves the more informative
#:     relation first, so the growth stops preferring the two relations that
#:     carry almost no class information.
#:
#: A relation type ABSENT from this table has MI -1.0 (served last).
VOCAB_MI_TABLE: dict = {
    "LINE_TERMINATION": 1.3274,
    "ILLUSORY_INDUCER": 0.8172,
    "COLOR_OPPONENT_BORDER": 0.8171,
    "CURVE_CONTAINMENT": 0.6986,
    "RADIALITY": 0.6966,
    "CONCENTRICITY": 0.5575,
    "SYMMETRY": 0.3760,
    "PARALLEL": 0.3126,
    "CONTACT": 0.3012,
    "BORDER_OWNERSHIP_EDGE": 0.2431,
    "SPIRALITY": 0.1909,
    "AMODAL_LINK": 0.1593,
    "ORIENTATION_CONTINUITY": 0.1576,
    "ORIENTATION_JUNCTION": 0.1391,
    "ORIENTATION_BEND": 0.1140,
    "COCIRCULAR": 0.1038,
    "BOUNDARY_ATTACHMENT": 0.0717,
    "JUNCTION_CONTOUR": 0.0705,
    "BOUNDARY_SUCCESSOR": 0.0517,
    "CONTOUR_CONTINUITY": 0.0445,
    "CO_LOCATED": 0.0235,
    "CURVATURE_SIGN_CONTINUITY": 0.0131,
}
#: The gate itself: when on, a relation type below the threshold may support
#: an admission but may not open one.
VOCAB_MI_GATE: bool = False
#: The node-signature slot MI the vocabulary is measured against: a relation
#: type below it cannot be a PRIMARY growth edge (it may support an admission,
#: but it may not open one).
VOCAB_MI_THRESHOLD: float = 0.52
#: [STAGE 9 / THE REDESIGN] UNIT-GATED ADMISSION.  When on, an admission
#: must rest on BOTH the node gate AND the consistency of the edge the pair
#: was REACHED BY: the traversed edge's two halves must agree on every axis
#: measured on both sides, to within the walker's existing BIN_TOLERANCE
#: (1 bin).  Neither alone is sufficient -- that is what makes the matching
#: simultaneous instead of sequential.  See
#: diagnostics/phase9_g_preregistration.md.
UNIT_ADMISSION: bool = False
#: with UNIT_ADMISSION: the ORDER proposal (D4) satisfies the edge condition
#: by its own topological test (_order_consistent on the arc positions).
#: OFF = the strict conjunction, under which an order proposal -- which
#: carries no measured agreement -- is refused.
UNIT_ADMISSION_ORDER_OK: bool = False
#: [STAGE 9 / THE REDESIGN] The growth serves the MORE INFORMATIVE relation
#: first: the proposal's MI is the maximum over the relation types that
#: proposed it, and it enters the serving key immediately after the tier.
#: The table is VOCAB_MI_TABLE; a type absent from it has MI -1.0.
MI_WEIGHTED_GROWTH: bool = False
#: [STAGE 10] GRADED GLOBAL MCS -- the correspondence as ONE global
#: optimisation, with the nodes and the relations decided together.
#:
#: The objective (pre-registered in diagnostics/phase10_preregistration.md):
#:     max  W_N·(1/|Q|)·Σ s(u,v)·x[u,v]
#:        + W_E·(1/|E_A|)·Σ a(e,e')·y[(u,v),(u',v')]
#:        - W_U·[(1/|Q|)·unmatched_q + (1/|C|)·unmatched_r]
#: with x one-to-one and y the AND of its two endpoint node-pairs.
#:
#: The constants, their meanings and the algebra of the unmatched term are
#: in the pre-registration.  The UNMATCHED term is a MATCHING BONUS (it is
#: algebraically +2·W_U per match), so the effective node threshold is
#: 2·W_U: a match must be worth more than that in node or edge evidence to
#: be made at all.
GRADED_MCS_ENABLED: bool = False
#: the node term's weight (the discriminative mass multiplies in when the
#: caller supplies one)
GRADED_MCS_NODE_WEIGHT: float = 1.0
#: the edge term's weight
GRADED_MCS_EDGE_WEIGHT: float = 1.0
#: the unmatched cost: a TENTH of a node's maximum evidence.  Big enough to
#: prefer covering a node over leaving it out, small enough that cardinality
#: does not dominate the evidence (it would at >= 0.25).
GRADED_MCS_UNMATCHED_COST: float = 0.10
#: the candidate floor: a pair with s(u,v) <= floor is not a candidate at
#: all.  NOT a lens-type restriction -- the graded similarity decides.
GRADED_MCS_CANDIDATE_FLOOR: float = 0.05
#: the candidates kept per node (the top-k by similarity per query node,
#: unioned with the top-k per reference node)
GRADED_MCS_TOP_K: int = 10
#: the budget caps; a truncation is REPORTED, never silent
GRADED_MCS_MAX_NODE_VARS: int = 60000
GRADED_MCS_MAX_EDGE_VARS: int = 300000
GRADED_MCS_MAX_SECONDS: float = 120.0
#: multiply the edge agreement by the redundancy-aware edge mass
#: (memory/cores.py::_effective_edge_weights)
GRADED_MCS_USE_EFFECTIVE_EDGE_WEIGHTS: bool = True
#: [STAGE 10, THE FIX] THE COHERENCE CHARGE.  The design: "a node pair with
#: disagreeing edges is NOT a match, no matter how similar the nodes look."
#: With beta > 0 the node's credit is CONDITIONAL on the unit's coherence
#: (the fraction of the node's relations the mapping preserves coherently):
#: the node term becomes
#:     Σ_i W_N·s_i·x_i·(1 − beta + beta·κ(i)),  κ(i) = (the preserved
#:                                                   relations at i)/deg(i)
#: and it is implemented EXACTLY (no new variable, no new constraint) by
#: charging every preserved unit the node credit it consumes:
#:     coef(y_e) = W_E·a_e/|E_A| − (W_N·beta/|Q|)·( s_{i1}/deg(u_{i1})
#:                                              + s_{i2}/deg(u_{i2}) )
#: 0 = off (the plain additive objective, the stage-10 pre-registered arm);
#: 1 = the design's own reading ("NOT a match": a pair whose relations
#: disagree earns no node credit).
GRADED_MCS_COHERENCE_BETA: float = 0.0
#: [FIX 3 / JOINT] A selected node pair must be covered by at least one
#: selected unit: x_i <= sum_{e incident i} y_e.  DARK.  Without this, the
#: MILP maps every node with any similarity and the edge term is a rounding
#: error.
GRADED_MCS_NODE_REQUIRES_EDGE: bool = False
#: [STAGE 10, THE FIX] THE ANCHOR PRIOR.  The tree's LIVE correspondence
#: weights a node pair by
#:     signature_similarity(u, v) * exp(-2.5 * hypot(dx, dy))
#: on the positions normalised into each subgraph's bounding box
#: (memory/cores.py::_mcs_accumulate's `_anchor_similarity`, and
#: `_anchor_weights` for the blocked path).  The graded global MCS must use
#: the SAME node weight: the signature alone does not identify the
#: counterpart -- MEASURED, the renderer truth's pairs have a LOWER signature
#: similarity (0.93) than the wrong pairs the solver prefers (0.97) -- while
#: the position does.  This is the tree's own parameter for the same thing on
#: the global path (P.MATCH_GLOBAL_ANCHOR_PRIOR).
GRADED_MCS_USE_ANCHOR_PRIOR: bool = False
#: [STAGE 10, THE FIX] THE LENS-BLOCKED CANDIDATE POPULATION.  The brief
#: allows a lens-type restriction "unless pre-registered", and the
#: measurement says it is needed: over the all-pairs population the solver
#: matches 262 nodes per pair against the incumbent's 159, and the extra
#: matches (the attribute nodes, matched to frame nodes) DISPLACE the true
#: pairs -- the one-to-one constraint then costs the correspondence its
#: recall.  The incumbent's correspondence is a per-lens-type assignment, so
#: this is the SAME POPULATION, and the difference the global solver makes is
#: that the relations can couple the lens types (which the per-lens
#: decomposition cannot).
GRADED_MCS_LENS_BLOCKED: bool = False
#: [STAGE 10] THE STATIC COHERENCE.  The MAPPING-INDEPENDENT coherence of a
#: candidate pair: how well v's relations match u's.  It is a constant of the
#: candidate pair, so it costs no variable and no constraint.  With beta > 0
#: the node's credit is multiplied by it -- the design's "a node pair with
#: disagreeing edges is NOT a match".
GRADED_MCS_STATIC_COHERENCE: bool = False
#: [STAGE 10, THE FIX] THE FRAME POPULATION.  The correspondence is over the
#: FRAME (matching/relation_frame.py) -- the lens types that carry structural
#: relations.  The attribute nodes attach only through CO_LOCATED, which is
#: PROXIMITY and excluded from the growth, so an attribute pair has no
#: structural edge to disagree about: under the vacuous-1.0 convention
#: ("relation-free nodes are identified by signature alone") it earns the FULL
#: credit and, because the one-to-one constraint is global, it DISPLACES a
#: frame pair.  This is the SECOND, INDEPENDENT fix (the coherence credit
#: changes what a pair is WORTH; this changes WHO may be matched at all), and
#: they are measured separately so the attribution is unambiguous.
GRADED_MCS_FRAME_ONLY: bool = False
#: [STAGE 10, ADDENDUM 4] THE RATIO OBJECTIVE (Dinkelbach).  "none" = the
#: plain additive objective; "objective" = the whole objective PER MATCH;
#: "relations" = the relation evidence per match (the node term absent).
#: The measured discriminator is per match: the truth preserves 2.30
#: relations per matched node, the solver's mapping 0.81 -- the same TOTAL.
GRADED_MCS_RATIO_MODE: str = "none"
#: the absolute tolerance on lambda's stabilisation (the ratio's scale is
#: ~4e-3, so this is ~0.25 %)
GRADED_MCS_RATIO_TOLERANCE: float = 1e-5
#: the Dinkelbach iteration cap
GRADED_MCS_RATIO_MAX_ITERS: int = 12
#: [STAGE 10] THE DETERMINISTIC WORK LIMIT: the solver's NODE count, not the
#: wall clock.  A time limit is NOT deterministic (the same program returns a
#: different mapping on a different machine, or at a different load), which
#: breaks the project's determinism mandate.  The same search work on every
#: machine gives the same result.
GRADED_MCS_NODE_LIMIT: int = 20000
#: the wall-clock safety net (it should not bind for a node-limited solve; it
#: is documented as a safety net, not as a control)
GRADED_MCS_MAX_SECONDS: float = 600.0

#: [STAGE 9 / CLUSTER C1] Admission by JOINT RELATION AGREEMENT.  When on, the
#: relation's joint agreement is the admission reason and the node signature is
#: a compatibility gate only (same lens class + the floor).  The node-side
#: RELATIVE gate is not applied in this mode: a rank, not a reason.
ADMIT_BY_JOINT: bool = False
#: with ADMIT_BY_JOINT: the relative margin on the agreement (the node side's
#: NODE_MARGIN value, applied to the agreement scale).
ADMIT_BY_JOINT_REL: bool = False
#: with ADMIT_BY_JOINT: the absolute floor on the joint agreement (0.5 =
#: agreeing within 2 of the 4-bin margin on every shared axis).
JOIN_THRESHOLD: float = 0.5
#: with ADMIT_BY_JOINT_REL: the relative margin on the agreement.
JOIN_MARGIN: float = 0.25
#: [STAGE 9 / CLUSTER C4] Attribute-side relations enter the correspondence:
#: the attribute nodes are correspondence members in their own right instead of
#: being attached afterwards.
ATTRIBUTES_IN_CORRESPONDENCE: bool = False

# Enclosure (interior-field difference across the edge) is sampled at several
# scales, in multiples of INTERIOR_PROBE_PX. This replaces a separate
# surroundedness weight with a multi-scale enclosure term.
BO_SURROUND_PROBES: tuple = (1.0, 2.0, 4.0)
# Log-odds weights for the ownership vote. Derived by logistic fit on a
# synthetic ground-truth corpus (diagnostics/_round10_C_fit.py), never from a
# score. Contrast polarity is deliberately NOT a voter: V2 ownership is largely
# polarity-independent, so polarity stays a linking/descriptor property.
BO_LOGODDS_WEIGHTS: dict = {"convexity": 1.0, "enclosure": 1.2, "t_junction": 0.8}

# DEPRECATED — retained for env overrides and probe call-site compatibility.
# The graded filter accepts and ignores these.
THETA_DISC_NORM: float = float(os.environ.get("THETA_DISC_NORM", "0.10"))
THETA_POS_MIN_CONTENT: float = 0.30
POOL_SIGMA_FLOOR: float = 0.10

# -----------------------------------------------------------------------------
# [U30 R1] DO NOT EMIT TEMPORAL/ACTIVATION EDGE CLASSES
# -----------------------------------------------------------------------------
# The U30 ruling (R1) retires the activation member emission path:
# emission of the activate/
#   CO_ACTIVATION, TRANSITION, SEQUENCE, SYNCHRONY, PERIODICITY, PERSISTENCE, CONTRAST
# is gated off by default and stays gated off.  Enum members stay until
# Phase-4 cutover deletes the residue.  Re-implementing temporal tracking
# as LEADS_TO is a separate future session: OUT OF U30 SCOPE.  This flag is
# the ONLY knob; the seven _run_* are gated at the call site, not per-binder.
# The U30 gate outcome (figground unchanged, U20 WRONG=0) is asserted in
# _u30_report.md before/after the change.
ACTIVATION_EMISSION_ENABLED: bool = False

# -----------------------------------------------------------------------------
# [U30] THE CATEGORY TAXONOMY SWITCH (Phase 2)
# -----------------------------------------------------------------------------
# EDGE_TAXONOMY_V2 = False (default): the take25 legacy edge emission is
#   the only emission that lands in the concept graph.  The v2 category
#   machinery in Binder is present but produces NO vp payloads, no merge
#   buffer entries, no EdgeCategory edges, and no extra work beyond the
#   flag test at each emit site.  Behavior is bit-identical to the
#   pre-Phase-2 tree.
# EDGE_TAXONOMY_V2 = True (Phase 2 dual-emission / Phase 4 cutover):
#   every emitter additionally (dual) emits its candidate pairs routed to
#   the 8 physical categories (EdgeCategory).  v2 edges land in the graph
#   AS EdgeCategory members, merged one edge per (src, dst, category) with
#   per-axis strongest-contributor merging and ABSENT=None for unmeasured
#   axes.  The legacy emission path runs unchanged.  At Phase 4 the legacy
#   emitters are retired under the same flag and this default flips only
#   with the §Decisions evidence in diagnostics/_u30_report.md.
# Per-category top-k (MAX candidates per category per step) is NOT a free
# constant: it is the measured 95th percentile of that category's pre-merge
# candidate volume on the 8 calibration cells, recorded in
# diagnostics/_u30_phase2_topk.md.  Until those numbers are measured, the
# v2 channel shares MAX_CANDIDATES_PER_CHANNEL exactly as the legacy one
# does (see diagnostics/_u30_phase2_plan.md).
EDGE_TAXONOMY_V2: bool = False

#: [M64 / PHASE 2.3] GATE THE CROSS-SCALE IDENTITY EDGE CHANNEL.
#:
#: `Binder._run_cross_scale_identity` (Pass 23) emits EDGE_CROSS_SCALE_IDENTITY edges
#: unconditionally, deriving the fine feature's register phase, octave ratio and drift
#: from cross-scale signature pairs.  The directive is to verify/gate it: with this flag
#: OFF (default) the channel is not emitted at all, so the shipped graph is bit-identical
#: to before; with it ON the channel runs and its contribution can be measured before any
#: representation change is built on top of it.
EDGE_CROSS_SCALE_IDENTITY_ENABLED: bool = False
# [STAGE 7 / PHASE 7] Per-category candidate cap for the v2 channel, read in
# `Binder._channel_process` callers.  It was read with an undeclared name and
# an empty-dict fallback (`getattr(P, "V2_MAX_CANDIDATES_PER_CATEGORY", {})`),
# so nothing in the tree could set it.  Declared as the empty mapping the
# read already falls back to: no behaviour changes, the knob is now real.
V2_MAX_CANDIDATES_PER_CATEGORY: Dict[str, int] = {}


# --- SURFACE_GROUPING binder (v8) ---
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
# Local neighbourhood scale and hard normal-agreement / material-difference
# gates. Spatial neighbourhood radius is RadiusMult * max(L_med, scale); a
# pair whose normal angle exceeds MaxNormalDeg or whose normalized material
# difference (lum / hue / sat / tex, hue shortest-arc) exceeds MaxMaterialDiff
# is not a SURFACE link.
SURFACE_GROUPING_RADIUS_MULT = 1.5
SURFACE_GROUPING_MAX_NORMAL_DEG = 30.0
SURFACE_GROUPING_MAX_MATERIAL_DIFF = 0.30

#: [M64 / PHASE 2R.3b] RUN THE SURFACE-GROUPING EDGE PRODUCER POST-TIER-3.
#: Surface detections are emitted by SurfaceLens in the HIGHER-LENS tier, which
#: the pipeline drives AFTER `binder.step`.  The in-step call to
#: `_run_surface_grouping` therefore never saw Surface detections and emitted 0
#: edges (the `dead_edge_zero_mass` entry).  With this flag ON, the pipeline
#: re-invokes `_run_surface_grouping` once the higher tier has bound its
#: Surface detections, so the surface-similarity edges are actually produced.
#: Default OFF keeps the shipped path bit-identical.
EDGE_SURFACE_GROUPING_POST_TIER3: bool = False

# =============================================================================
# 13. EXTRACTION: BINDERS (order-1)
# =============================================================================
# §2.3. Constants for order-1 binder signal functions.

TRANSITION_ONSET_LAG = 1  # Fixed at 1 step (§1.12)
CO_MOTION_MIN_FRAMES = 3  # v30 §2.1.4 θ_comotionFrames: min co-occurrence frames
CONTACT_R_MED_BOOTSTRAP = 1.0  # §1.12 CONTACT bootstrap default
TOPOLOGY_K_MAX = 4  # K_TOPOLOGY
TOPOLOGY_RADIUS_MULT = 2
DEGREE_RADIUS_MULT = 1
# [D2/Seam-4] Scale-adaptive DEGREE radius: R_eff = max(κ·L, floor) with L
# the median nearest-neighbour distance among positioned anchors. The law
# is scale-invariant (grid units, meters, pixels) — no absolute clamp
# bounds, which would re-hardcode a single metric scale. The floor only
# guards the degenerate co-located-anchors case (L = 0).
DEGREE_KAPPA = 1.5
DEGREE_RADIUS_FLOOR = 1e-6
ETA_SEQ_AGE = 0.1  # §1.12 SEQUENCE age decay
CONTRAST_MIN_OBS = 5  # Min observations for contrast signal
PERIODICITY_MIN_INTERVALS = 3  # Min intervals for periodicity signal
PERSISTENCE_CHANGE_THRESHOLD = 0.1  # "B changes" magnitude threshold

# =============================================================================
# 14. EXTRACTION: BINDERS (order-2) — REMOVED
# =============================================================================
# Structural similarity is no longer a binder: comparing edge-neighborhoods is
# a measurement, not an observed relation, so it emits no §2.8 edge type and
# lives in structural_similarity.py as a pure operator (§1.5, §4.12, §6.4.1).
# The order-2 binder's constants (STRUCT_SIM_NEIGHBORHOOD_DEPTH,
# STRUCT_SIM_MIN_OVERLAP, STRUCT_SIM_MAX_NODES) were deleted with it; the
# operator's own weights/threshold are defined once, under §20.

# =============================================================================
# 15. EXTRACTION: SELF-BINDERS (DEPRECATED / REMOVED)
# =============================================================================

# =============================================================================
# 16. EXTRACTION: QUANTIZATION
# =============================================================================
# Q_* values drive the constitutional R_j ranges in primitives.py.

Q_P = 0.1  # Persistence quantization
Q_S = 0.1  # Feature-vector stability quantization
Q_R = 0.05  # Relational distance quantization
Q_D = 1.0  # Degree quantization
Q_DELTA = 0.5  # Structure feature-delta quantization
Q_T = 1.0  # Time quantization
PAD_DIST = 20  # Topology absent-neighbor sentinel
DEG_MAX_3D = 8  # 3D contact degree maximum
DEG_MAX = 50  # Legacy 2D degree maximum

# =============================================================================
# 17. BINDER THRESHOLD MECHANISM
# =============================================================================
# §2.7. Structurally identical to lens θ, applied per relation channel.

THETA_CHANNEL_BASE_INIT = 0.15  # Lowered from 0.5. §2.7 thresholds must
                                # overlap the emittable signal band, which
                                # for self-binders is [0, ~0.2]. A 0.5 start
                                # never intersects real signals before the
                                # channel decays to floor, and empty-candidate
                                # steps (now homeostatic) still need to reach
                                # an entry threshold below ~0.17 to fire.
DELTA_CHANNEL_HYST = 0.02
KAPPA_CHANNEL_THETA = 0.05
RHO_CHANNEL_TARGET = 0.2
ETA_CTX_CHANNEL = 0.05
ETA_FAT_CHANNEL = 0.05
BETA_F_CHANNEL = 0.95
KAPPA_C_CHANNEL = 0.05
KAPPA_R_CHANNEL = 0.05
THETA_CHANNEL_MIN = 0.05        # Lowered from 0.1. A silent channel's
                                # homeostatic floor must sit below the
                                # smallest meaningful signal. Low-signal
                                # candidates from a one-bin BOUNDARY shift
                                # carry signal ~0.056; the entry threshold
                                # (theta_eff + DELTA_CHANNEL_HYST = 0.07)
                                # must be reachable from theta_eff = MIN.
THETA_CHANNEL_MAX = 0.9

# =============================================================================
# 18. BUILDER
# =============================================================================
# §4.22. Every constant listed in the Builder parameter table.

# Freshness and selection
TAU_FRESH = 50
ETA_FRESH = 0.2
THETA_CURIOUS = 0.3
THETA_STERILE = 0.1
ETA_SURPRISE = 0.3

# Stall detection
W_STALL = 20
STALL_THRESHOLD = 0.7
KAPPA_REF = 0.1
EPS_REF = 0.01

# Excursion bounds
TAU_EXCURSION_MAX = 100
TAU_EPISTEMIC_MAX = 50

# Basin and Spine maintenance
K_MAIN = 500
THETA_BASIN_FULL_RECOMPUTE = 0.5

# Frontier lifecycle
THETA_PRUNE_FRONTIER = 0.01
K_PRUNE_FRONTIER = 30

# Value function inputs
F_RECURSIVE_DEPTH = 3
LAMBDA_RECURSIVE = 0.7
THETA_FERTILE_PERCENTILE = 90  # §4.7 dynamic θ_fertile
RF_MIN_FERTILE = 1.0  # §4.7 θ_fertile floor
K_FERTILE = 100  # §4.7 θ_fertile recomputation cadence
FERTILE_MIN_POPULATION = 20
# [P0-2] Cold-start rescue: guarantee a non-empty fertile set when at
# least one crystallized concept has positive EF but sits below the
# percentile-derived candidate threshold. The 5% margin prevents ULP
# chatter near top_val; the 10% retighten margin prevents mode
# oscillation when top_val hovers near the candidate boundary.
FERTILE_ADMIT_MARGIN = 0.05
FERTILE_RETIGHTEN_MARGIN = 0.10

# [P0-3] Bootstrap-aware membership re-observation. A candidate is
# partially re-observed when at least this fraction of its members are
# present this step AND every edge with both endpoints present is
# active per §1.12. Fractional credit is accumulated in a per-candidate
# member_accum; each time it crosses 1.0, N_conf increments by 1.
THETA_MIN_PRESENT_RATIO = 0.5  # [P0-3] partial re-observation presence floor
TAU_MIN = 1.0  # §4.7 proximity smoothing floor
TAU_SAMPLE_SIZE = 100  # §4.7 pairwise sample cap

# Value function weights (§4.6.2)
BUILDER_ALPHA = 0.4  # F_expected weight
BUILDER_BETA = 0.4  # F_recursive weight
BUILDER_GAMMA = 0.2  # W weight

# Path/outcome pairs (§4.15)
W_SUCCESSOR = 20  # Steps to observe outcome after path
THETA_PAIR_TRIALS = 3  # Trials before emitting (P, S) pair

# Seeding, expansion, MCS backtracking
W_SEEDING_MAX = 500
BUILDER_EXPANSIONS_PER_STEP = 1
K_AMB = 100  # Typed-constrained MCS backtracking cap

# Analogical registration cadence (§8.11)
K_ANALOGICAL = 500

# Initial reliability scaling (§5.6, §4.22)
KAPPA_INIT = 0.8

# Surprise interaction with CF (§8.6.3)
ETA_CF_SURPRISE = 0.3

# [Phase 1 Decision 1] ConceptGraph three-signal pruning thresholds.
THETA_A = 0.05
THETA_RF = 0.001
# Fertility-protected pruning (§P3). Concepts with EF_combined >= this
# threshold are exempt from pruning: they are currently fertile, so
# culling them destroys downstream structure.
# NOTE: the spec (§P3) writes this as 0.1 * RF_MAX. With RF_MAX = 1e9
# this resolves to 1e8, a very high bar against realistic EF_combined
# values (clamped at RF_MAX but typically far below it). Expect the
# gate to be a no-op on the first landing; calibrate from
# `pruning_ef_max` in the concept_graph diagnostics once pruning
# activates.
THETA_FERTILE_PROTECT = 0.1 * RF_MAX
# §P3 specificity gate. spec = 1 / (1 + KAPPA_SPEC · avg_activation_ema)
# with KAPPA_SPEC = 4 and avg ∈ [0, 1] (activation is binary via
# heaviside → avg is a convex combination over {0,1}), so
# spec ∈ [0.2, 1.0]. Prunable requires spec < THETA_PRUNE_SPECIFICITY,
# i.e. avg > 0.25. Concepts firing less than a quarter of steps are
# protected as selective; concepts firing a quarter or more are treated
# as hub-like and are pruning-eligible (subject to the other gates).
THETA_PRUNE_SPECIFICITY = 0.5
# [Phase 1 Decision 1] Per-step eviction cap: prevents mass extinction
# when many dormant concepts cross the three-signal threshold in one step.
MAX_PRUNE_PER_STEP = 10

# =============================================================================
# 19. CONSOLIDATOR
# =============================================================================
# §5.13. Constants not already defined above (THETA_PAIR_TRIALS, K_CONSOLIDATE,
# CORE_SIZE_CAP_*, KAPPA_INIT are shared and defined in §5/§18).

# [DESIGN OBSERVATION] K_CONSOLIDATE = 500 means zero transfer ever
# fires in episode one on any episodic benchmark (rooms 490, tool 98,
# minigrid 597 — all end before the first tick). This is correct for
# continuous/long-running workloads. For episodic benchmarks, consider
# firing the first tick earlier or at episode end. Not fixing now;
# flagging for future design review.
K_CONSOLIDATE = 500  # §4.22, §5.13
# [G.2.2] Maximum number of real extraction attempts for a concept
# whose category-core extraction returned None. A budget-starved
# extraction succeeds on the next sweep; a genuinely unextractable
# concept is abandoned after this many attempts. Bounds sweep cost
# without sacrificing the starvation recovery this parameter exists
# to enable. The abandonment happens on the (N+1)-th sweep encounter
# without calling the extractor again.
MAX_CATEGORY_EXTRACTION_ATTEMPTS = 3
THETA_CATEGORY_INSTANCES = 5
THETA_CATEGORY_DIVERSITY = 0.5
THETA_CONTAINMENT = 0.95
THETA_GROWTH_PLATEAU = 0.01
M_PLATEAU = 100
KAPPA_RELIABILITY = 0.05
# [K.7] Core minimization floor. _minimize_core's only constraint is
# _classify_prefiltered (containment against every positive, no negative);
# a tiny core satisfies that vacuously -- a 2-edge core scores 1.0 against
# every positive -- so the floor is what stops the minimizer collapsing a
# core to noise. floor = max(MIN_CORE_STRUCTURAL_ELEMENTS,
# int(MIN_CORE_SIZE_RATIO * pre_edges)).
MIN_CORE_STRUCTURAL_ELEMENTS = 3      # absolute edge floor
MIN_CORE_SIZE_RATIO = 0.3             # retain >= 30% of original edges

# [G.2.1] Despite the name, this bounds MCS calls per EXTRACTION,
# not per step. Multiple extractions at one step each get a full
# budget (see consolidator._begin_extraction_budget for why). Renaming
# deferred to avoid a cross-module parameter change.
#
# [K.7 -> Phase L] The K.7 branch carried a raise to 100000 to test whether
# the budget blocked classification. It does not: the classify-only probe
# (K7_classify_probe_report.md) showed the entry classification is False for
# structural reasons, and the budget-10000 harness run died of OOM (the memo
# key is ~302 KB/entry, K7_budget10k_report.md). Reverted to 1000 here, per
# the standing constraint, while restoring the K.7 minimizer itself.
MCS_BUDGET_PER_STEP = 1000
# [L.1] Near-miss minimization. When the extension loop exits without
# classifying, _minimize_core can still run in "near_miss" mode: a removal is
# accepted iff it strictly increases min_pos - max_neg, subject to no negative
# crossing THETA_CONTAINMENT - NEAR_MISS_NEGATIVE_MARGIN. Entry requires a
# core that is close (every positive >= NEAR_MISS_THRESHOLD, no negative
# within the margin).
NEAR_MISS_THRESHOLD = 0.70            # min_pos must exceed this to enter
NEAR_MISS_NEGATIVE_MARGIN = 0.10      # max_neg must be below THETA_CONTAINMENT - this
NEAR_MISS_MCS_BUDGET = 4000           # per-extraction MCS call cap for near-miss mode

# --- DETERMINISM GUARD -- NOT A TUNING KNOB --------------------------------
# _EVID_TIE_GRID is the bucket width of the lexicographic tie-break in
# consolidator._find_best_extension (node-extension AND edge-extension sites):
#     key = (round(score / _EVID_TIE_GRID), tb)
# It must sit strictly BETWEEN float noise and the smallest real score gap:
#   * above float jitter (~1e-11), so nondeterministic last-bit differences
#     land in the same bucket and the content hash resolves them;
#   * below the smallest observed positive top-two gap
#     (2.7604159041905163e-08 at seeds 0 and 42, on the graded-param tree
#     after the Pass-23 edge vocabulary landed: probe's distinct margin
#     values = 17 per seed, so param_sim genuinely varies), so genuine
#     distinctions stay in different buckets and the hash never overrules
#     the score.
# The earlier coarse value (1.38e-08, from a pre-calibration gap of
# 1.38e-07) left only a 2x margin below the then-current min gap -- and a
# coarser grid (e.g. 0.0017857) would bucket both members of such a
# top-two pair together and hand the decision back to the hash --
# reintroducing the bug for exactly the near-ties that matter most.
# Derivation: min_positive_gap / 10 = 2.76e-08 / 10. DO NOT tune this
# against benchmark numbers -- it is a determinism guard. A grid at or above
# the minimum real gap collapses every score into one bucket and turns
# selection into a pure hash lottery, reintroducing (worsening) the bug this
# exists to fix. If a future probe run reports a smaller minimum positive
# gap, re-derive it (min_gap / 10) instead of hardcoding.
# Sanity: grid 2.76e-09 >> float noise 1e-11 (276x), and << min gap
# 2.76e-08 (10x) -- strictly inside the required window.
_EVID_TIE_GRID: float = 2.76e-09

# [Bundle A] Per-call MCS memo cap (discriminative_core scope). 1.26M
# submissions/tick collapse to ~196 unique pairs; 100k entries bounds the
# memo far above any single-tick unique set while capping memory.
MCS_MEMO_MAX_ENTRIES = 100_000
# [Bundle B0] Three-tier classification prefilter master switch. Verification
# toggle: running with False reproduces the unfiltered baseline for core
# library identity comparison.
B0_PREFILTER_ENABLED = False

# [B3/§5.8.2] Observation-window ring buffer (discriminative trigger).
# Capacity must admit θ_instances distinct positives with headroom for
# diversity; max age prevents fossil windows from ever firing the trigger
# (K2). Windows are content-deduplicated, so capacity bounds STRUCTURALLY
# DISTINCT situations per label, not raw steps.
LABEL_WINDOW_CAPACITY = 8
LABEL_MAX_AGE_STEPS = 1000
LABEL_MIN_INSTANCES = THETA_CATEGORY_INSTANCES

# [Batch D3] Category-producer unification. §5.8.2's diversity condition is
# no longer a hard TRIGGER predicate: the ObservationWindowBuffer's own
# diversity gate duplicated THETA_CATEGORY_DIVERSITY and, because buffered
# positives are content-deduplicated windows that frequently sit in one
# spatial region, it silently blocked every category core on structurally
# uniform label windows (the gate could never be satisfied for the very
# labels the §5.8.2 trigger exists to consolidate).
#
# Diversity now SOFTENS the new core's initial reliability instead:
#     factor      = clamp(div(W+) / TARGET_DIVERSITY, MIN_RELIABILITY_FACTOR, 1)
#     reliability = KAPPA_INIT * factor
# so a uniform positive set still produces a core, but one that starts
# with MIN_RELIABILITY_FACTOR of the reference reliability and must earn
# reliability (§5.6 κ_reliability) before it can drive the Mapper.
#
# MIN_DIVERSITY_FLOOR remains a hard floor on degenerate positive sets
# (structural spread ≈ 0), which carry no discriminating structure at all.
TARGET_DIVERSITY = 0.30
MIN_RELIABILITY_FACTOR = 0.25
MIN_DIVERSITY_FLOOR = 0.01

# §5.3.2 autonomous template materialization — reserved node-ID namespace.
# Materialized template nodes are NOT pattern nodes in the graph's store;
# they must never alias a live pattern-node ID (§1.11's single monotonic
# counter allocates upward from 0 and cannot reach this band), nor collide
# with previously materialized blocks (the consolidator-owned allocator
# hands out strictly increasing blocks from this base). Within signed
# 64-bit serialization range (§2.6 byte-level closure).
TEMPLATE_NODE_ID_BASE = 1 << 62

# =============================================================================
# 20. MAPPER
# =============================================================================
# §6.8. THETA_CONTAINMENT and MAX_SITUATION_SIZE are defined above.

H_SITUATION = 2
THETA_SITUATION_EDGE = 0.2
TAU_TRANSFER = 0.4
QUERY_CACHE_TTL = 10
# [Batch D2] Per-step cap on §6.6.2 "What is this?" queries issued by the
# Pipeline — the category-query CALLER. `Mapper.query_category` existed with
# no caller at all: CATEGORY cores were extracted (Trigger 2A and the
# label-window trigger) but never queried, so their reliability was never
# exercised and `category_labels_returned` could only ever be 0. The cap
# bounds per-step caller cost (each query runs a §6.4 identification over
# the situation subgraph) while covering every informative label in use
# (≤ 4 distinct effect atoms are simultaneously present on the environments
# in use). Deterministic order: labels are sorted by serialize_value.
K_CATEGORY_QUERY_MAX = 4
THETA_CATEGORY_MIN_POSITIVES = 3

# [DEPRECATED in Step 6; will be deleted in Step 8] Legacy MCS thresholds
THETA_MCS_BY_FAMILY = {
    "EVENT_CAUSAL": 0.6,
    "TEMPORAL_CHAIN": 0.7,
    "SPATIAL_OBJECT": 0.5,
    "RECURSIVE_COMPOSITION": 0.6,
    "CROSS_DOMAIN_PATTERN": 0.5,
    "CHUNK": 0.5,
}
THETA_MCS_DEFAULT = 0.5
THETA_MCS_CATEGORY = 0.6

# [Step 6a] Evidence readout thresholds
# DEPRECATED (Stage 2): Superseded by EVIDENCE_LAMBDA_NODE + EVIDENCE_LAMBDA_EDGE.
# Retained for backward compatibility with external probe scripts.
EVIDENCE_LAMBDA_ABSENCE: float = float(
    os.environ.get("EVIDENCE_LAMBDA_ABSENCE", "0.0")
)
if EVIDENCE_LAMBDA_ABSENCE < 0.0:
    raise ValueError("EVIDENCE_LAMBDA_ABSENCE must be >= 0")

THETA_EVIDENCE_POS: float = float(
    os.environ.get("THETA_EVIDENCE_POS", "0.35")
)
THETA_EVIDENCE_NEG: float = float(
    os.environ.get("THETA_EVIDENCE_NEG", "0.60")
)
EVIDENCE_GAP_THRESHOLD: float = float(
    os.environ.get("EVIDENCE_GAP_THRESHOLD", "0.05")
)
EVIDENCE_MIN_BALANCED: float = float(
    os.environ.get("EVIDENCE_MIN_BALANCED", "0.15")
)

THETA_EVIDENCE_BY_FAMILY: Dict[str, float] = {
    "EVENT_CAUSAL": 0.30,
    "TEMPORAL_CHAIN": 0.35,
    "SPATIAL_OBJECT": 0.25,
    "RECURSIVE_COMPOSITION": 0.30,
    "CROSS_DOMAIN_PATTERN": 0.25,
    "CHUNK": 0.25,
}
THETA_EVIDENCE_DEFAULT: float = 0.25
THETA_EVIDENCE_CATEGORY: float = 0.35

# Phase 2/4 — identity tier.
# Strong: score >= (family_threshold + THETA_IDENTIFY_DELTA).
# Weak:   passes match_all's family filter but < strong.
# Delta = 0.0 disables the tier (every match strong); 4-mode
# classification degenerates to FIRED-only. Useful diagnostic fallback
# if the coverage gate proves too aggressive on a given benchmark.
THETA_IDENTIFY_DELTA = 0.1

# Replaces THETA_FIRED_COVERAGE as the trivial-match gate. A match
# must have BOTH:
#   (a) at least MIN_MATCHED_ELEMENTS matched elements
#       (matched nodes + matched edges), and
#   (b) at least MIN_MATCHED_EDGES matched edges.
# Query-size-independent. SC11's query-relative coverage gate blocked
# legitimate small-core matches: 2-node/5-edge cores scored 0.714 on
# 30-node queries with coverage 2/30 = 0.067, below the 0.15 gate.
#
# Audit C2: matched_elements >= 4 alone admits 4-node/0-edge
# co-occurrence matches — the exact trivial class SC11 blocked, just
# larger. The edge companion closes that hole without affecting the
# rooms target (2 nodes / 3 edges = 5 elements / 3 edges).
# DEPRECATED (H.4b.7): superseded by MIN_MATCHED_ELEMENTS_PCT and
# MIN_MATCHED_EDGES_PCT. Retained for external reference and for mapper.py's
# import-time range guards; no longer consumed by the identity gates in
# query_identification.
MIN_MATCHED_ELEMENTS = 4
MIN_MATCHED_EDGES = 2

# [DEPRECATED in Step 8: superseded by evidence readout in query_identification]
# [H.4b.7] Percentage-based identity gates. The old absolute gates were
# calibrated for Hungarian's denser correspondences. The sparse greedy
# matcher can produce fewer matched pairs on large cores, so an absolute
# integer gate falsely rejects valid matches.
#
# FLOOR = 0 for edges: edgeless cores/queries must not permanently fail
# identity. The gate reads: matched_edges >= max(FLOOR, int(PCT * min_size)).
MIN_MATCHED_ELEMENTS_PCT = 0.15
MIN_MATCHED_ELEMENTS_FLOOR = 2
MIN_MATCHED_EDGES_PCT = 0.10
MIN_MATCHED_EDGES_FLOOR = 0


# DEPRECATED. Retained for external reference. No longer used as a
# gate; coverage is computed per-match as a diagnostic scalar
# (`identity_coverage_max` on the Mapper, cumulative across episodes).
THETA_FIRED_COVERAGE = 0.15

# Per-bucket cap on Identity objects. match_all sorts by score
# descending; the top-N per bucket survive. Dropped matches increment
# `identities_capped_this_call`.
MAX_IDENTITIES_PER_BUCKET = 20

# Phase 3 (opt-in; not wired by default).
H_FIRE = 2
LAMBDA_ACT = 0.7
THETA_SITUATION = 0.2

# [Batch E] Near-miss edge decay / recency inclusion in situation subgraphs.
# An edge below THETA_SITUATION_EDGE is admitted into the induced situation-
# subgraph edge set iff it carries recent POSITIVE evidence via one of:
#   (2) e.observed_at >= t - W_SITUATION_RECENCY and e.pending_signal > 0.0
#   (3) e.time_since_coact <= TAU_SITUATION_COACT
# The pending_signal gate on clause (2) closes audit E6-03: observed_at is
# stamped on every upsert (including signal=0.0), so without the gate a
# freshly stamped zero-signal edge would enter the situation as structure
# for ~21 steps. Clause (3)'s counter resets only on signal > 0, so it is
# positive-evidence by construction.
# Spreading weight is unaffected (RULE 3).
W_SITUATION_RECENCY = 20
TAU_SITUATION_COACT = 5

# [Phase 1 Decision 4 / P2-7] Similarity-graph parameters.
SIMILARITY_EDGE_THRESHOLD = 0.60
MAX_SIMILARITY_NEIGHBORS = 20
N_SIMILARITY_ACTIVATE = 50
K_SEED = 3
K_NEIGHBOR_SCAN = 100
MAX_HOPS = 2
THETA_TRUST_NEIGHBORHOOD = 0.85
N_FORCE_FLAT = 10
# [v13 / SC-YY] Transient anti-ossification state cap; cleared on exceed.
SIMILARITY_STATE_CAP = 500
# [v13 / SC-XX] Persistent similarity-graph cap; liveness-filtered on exceed.
SIMILARITY_EDGE_CAP = 5000

# =============================================================================
# STRUCTURAL SIMILARITY OPERATOR (§1.5, §4.12, §6.4.1)
# =============================================================================
# Weights of the closed-form structural score. The operator itself lives in
# structural_similarity.py (pure, stateless — it is NOT a binder and emits no
# edges). Same weights are used for the node and the edge dimension.

STRUCT_SIM_W_SIZE = 0.3
STRUCT_SIM_W_TYPE = 0.3
STRUCT_SIM_W_ALIGN = 0.4
STRUCT_SIM_ALPHA = 0.5
STRUCT_SIM_MIN_OVERLAP = 0.5

# Bounded fixed-point budget for organization_alignment's relational
# refinement (rounds of Hungarian re-assignment over grounded pair quality
# q = sig_sim × relational agreement; iteration exits early once the
# correspondence stabilizes, so typical cost is 2-3 rounds). Coupled
# cross-type correspondences relax roughly one type-layer per sweep, so
# the budget scales as ~2 sweeps over the lens-type count; polynomial per
# round, and multi-start selection (organization_alignment) arbitrates
# rival correspondence basins by total grounded quality.
STRUCT_ALIGN_REFINE_ROUNDS = 6

# =============================================================================
# PHASE 5 -- FUZZY GRADED MATCHER (matching/alignment.py, calibration.py,
# consensus.py, search.py, fuzzy.py)
# =============================================================================
# The robust fuzzy graded matcher. Node similarity is the population-overlap
# similarity already produced by TypedSignature.similarity; this layer adds
# global-consistency alignment (seeded from the approximate Hungarian),
# an explicit unmatched cost, symmetric coverage, systematicity weighting,
# null-calibrated mass with the 0.85 conjunction floor REMOVED, background-
# calibrated per-class scoring, multi-vote consensus with stored disagreement,
# and best-first extension search with anytime budgets.

# Use global-consistency alignment for correspondence in the live MCS path.
# DARK by default (A/B in the Phase 6 protocol): it changes every MCS score, so
# it is built and switchable now and validated before any default flip. The
# mechanism is fully live via matching/fuzzy.py regardless of this flag.
MATCH_GLOBAL_CONSISTENCY_ENABLED = False
# [U31 / S2b] The graded population DISTANCE (matching/population_distance.py)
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
# [U31 / S2c] Sound pre-filters.  DARK until the score-preserving proof runs.
MATCHER_PREFILTER: bool = True
# Explicit price of leaving a node unmatched. 0.0 = the classic "any positive
# similarity may match" behaviour; > 0 makes unmatched a priced decision.
MATCH_UNMATCHED_COST = 0.0
# [PHASE 3 / F2] Derive the rejection price from the objective's own scale:
# the arithmetic mean of POSITIVE node similarities over the same-lens
# candidate matrix.  A pair must beat the average candidate to be admitted;
# no labels and no matrix tuning enter the value.  DARK by default.
MATCH_UNMATCHED_COST_DERIVED: bool = False
# [MISSION 12 / step 3] Content-keyed signature similarity cache, shared across
# pairs inside one process: `matching/sig_sim_cache.py` keys on the WHOLE
# signature content (class, relation, quantized bins, graded population) plus the
# lens and the two tolerance flags, and returns the shipped `_sig_similarity`
# call's own value.  DARK: off means the shipped per-pair call, bit for bit.
# Not in `_FRONTEND_SWITCHES`: it changes no graph.
MATCH_SIG_SIM_CACHE: bool = False

#: [M45 / 1] `MATCH_ALIGN_MEMO` -- one alignment per graph pair, per process.  The sparse alignment
#: is a pure function of the two PLACES-ONLY views, their signature maps and the MATCH_/PARTIAL_/
#: EDGE_MATCH parameter values; the dense layer is passed beside it (`dense_wiring`) and read only
#: AFTER the alignment returns, so arms A and B ask the identical question and must get the identical
#: answer.  Memoised, the second arm pays the credits and not the search.  The key holds the two
#: graphs themselves (so an `id()` cannot be recycled under a live entry) and a digest of every
#: parameter the aligner can read (so a flag change cannot be served a stale answer).
MATCH_ALIGN_MEMO: bool = True

#: [M45 / step 1b] `MATCH_ALIGN_SHARE_SIM` -- one node-similarity grid per graph pair, shared by the
#: two directional passes.  The grid is `signature_similarity_matrix`'s (`matching/signature_matrix.py`),
#: which is the same function the per-pair loop calls, evaluated in vectorised blocks: measured on the
#: pinned same-object pair it is bit-identical to `_sig_similarity` (0 differences in 200 000 random
#: pairs) and fills 1,530 x 1,649 entries in 0.72 s where the 150 k candidate pairs alone cost 2.1 s
#: as scalar calls.  The reverse pass reads the array's TRANSPOSE -- the same doubles, no refill.
#: A value can therefore not move: with the flag off, the old scalar loop runs unchanged.
MATCH_ALIGN_SHARE_SIM: bool = True

#: [M46 / dense-in-match] `PLACEMENT_DENSE_IN_MATCH` -- the dense layer's evidence enters the
#: ALIGNMENT instead of the score.  The audit measured the blended dense term as anti-predictive
#: (dense-only AUC 0.167 on the door's own cells: the true pair earned 63.7 units of wiring credit
#: against a false pair's 241), while dense CONTENT alone carries identity (bag AUC 0.639).  With
#: this on, each place gets one vector -- the mean content of the dense nodes it owns -- and the
#: seed matrix gains a per-place-pair similarity that is STANDARDISED WITHIN ITS ROW, so only the
#: excess over that row's own chance survives (`joint_mcs._dense_match_boost`).  A place carrying no
#: dense node keeps its sparse value exactly; a pair with no dense evidence at all is the sparse pair
#: bit for bit.  Off: nothing changes, and every shipped number stands.
PLACEMENT_DENSE_IN_MATCH: bool = False

#: [M46] the weight of the dense term in the seed matrix, when it is on.  ONE pre-stated value, not
#: a swept parameter: the two terms have the same units (a similarity in [0, 1]) and the dense term
#: is chance-corrected, so an equal split is the neutral choice.
PLACEMENT_DENSE_MATCH_ALPHA: float = 0.5

#: [M45 / 2-3] `PLACEMENT_SIDE_DISK_CACHE` -- the placement payload on disk.  A `Side` is a pure
#: function of (graph, pixels, switches) and it costs ~10 s to build; the process memo in
#: `placement_matcher._SIDE_CACHE` is per worker and per run, so every read re-pays it for every
#: image.  Keyed by the GRAPH's own cache key (`placement_cache.key_for`: pixels + front-end switch
#: digest + source digest) plus the frozen bundle, so an entry can only be served to the
#: configuration that would have built it.  It is a memo of a pure function: no score can move.
#: `Topology/m45_prebuild.py` fills it ahead of a read.
PLACEMENT_SIDE_DISK_CACHE: bool = True

# [PHASE 3 / F1] Isolated frame nodes stay in the graph as context but earn
# no correspondence credit and are not paired.  DARK by default; the
# historical behaviour pairs every node with a positive signature similarity.
MATCH_EXCLUDE_ISOLATED_FROM_CORRESPONDENCE: bool = False
# [PHASE 3 / FIX 1] Relational conjunction at the correspondence: the final
# quality filter uses beta=1 and the pair weight is sim*(1-beta)+beta*rel.
# DARK.
#
# [AUDIT 2026-11-15] THE FIRST CLAUSE USED TO READ "isolated nodes get rel=0
# (not 1), the pair weight is sim*rel".  Both are now the UNCONDITIONAL
# behaviour of matching/alignment.py: an edgeless side has no relational
# support (0.0, not 1.0 -- the old reading paid 1.82x more for the ABSENCE of
# structure than for the PRESENCE of a tenth of it), and the pair weight is
# ADDITIVE (sim*(1-beta) + beta*rel), so the relations can outbid appearance
# rather than only discount it.  The flag therefore governs ONLY the weight of
# the relational term (beta = 1 against MATCH_SYSTEMATICITY_WEIGHT); with it
# off the historical multiplicative modulation is not reproduced.
MATCH_RELATIONAL_CONJUNCTION: bool = False
# [AUDIT 2026-11-15 / NEEDS] May the CLASS-LABELLED mutual information enter
# the unsupervised correspondence?  P.VOCAB_MI_TABLE holds, per relation type,
# the mutual information between the type's measured pattern and the CLASS
# LABEL (measured on a labelled corpus against renderer truth).  Reading it
# decides WHO may be admitted (VOCAB_MI_GATE) and in which ORDER the growth
# happens (MI_WEIGHTED_GROWTH) -- i.e. the correspondence itself -- which the
# module's own contract forbids ("no class labels in the correspondence").
# OFF by default: with it off those two switches are INERT and the MI reads
# -1.0 for every type.  Turning it on is a deliberate opt-in to the
# class-labelled measurement, not a configuration.
MATCH_WALKER_ALLOW_CLASS_MI: bool = False
# [PHASE 3 / FIX 1] Anneal beta 0 -> 1 over the refinement rounds:
# beta_k = (k+1)/(rounds-1), k=0..rounds-2; the final round and the final
# quality filter run at 1.0.  Pre-registered.  DARK.
MATCH_ALIGN_BETA_ANNEAL: bool = False
# [PHASE 3 / FIX 1] Bias the seed by incident relation-type overlap so the
# pure node-similarity Hungarian cannot start from an arbitrary same-lens
# pairing.  DARK.
MATCH_ALIGN_RELATIONAL_SEED: bool = False
# [TUNE / LENIENT EDGES] Partial credit for an UNMAPPED partner.  The
# historical alignment gives it 0; structural_similarity already has the
# occlusion-credit idea.  Values 0.0 (old), 0.25, 0.5 are the tuning arms.
MATCH_ALIGN_UNMAPPED_CREDIT: float = 0.0
# [TUNE / LENIENT EDGES] Down-weight a node with no incident relation instead
# of removing it.  1.0 = old; 0.5 = the tuning arm.
MATCH_ISOLATED_NODE_WEIGHT: float = 1.0
# [B8] Floor for MATCH_EXCLUDE_ISOLATED_FROM_CORRESPONDENCE.  The flag is a
# DOWN-WEIGHT, not a deletion: a zero weight makes an edgeless graph pair
# score identically (0) for every class and argmax falls to the alphabetical
# tie-break.  The floor keeps the node term measurable; it is not a tuning
# knob, it is the smallest weight that still measures something.
MATCH_EXCLUDE_ISOLATED_FLOOR: float = 0.5
# Weight of the relational (systematicity) modulation of the alignment.
MATCH_SYSTEMATICITY_WEIGHT = 0.5
# Bounded fixed-point rounds for the global alignment refinement.
MATCH_ALIGN_ROUNDS = 4
# Pair-evaluation budget for the refinement. None = unbounded.
MATCH_ALIGN_MAX_PAIR_EVALS = 200000

#: [M43] PRUNE THE ALIGNMENT'S CANDIDATE NODES BY GRADED CONTENT SIMILARITY, BEFORE IT RUNS.
#: The shipped aligner builds the FULL n x m content matrix and then searches it; on a joined
#: view-graph (every lens the machinery extracts, plus the dense nodes) that is ~8.5 million
#: `_sig_similarity` calls per directional pass, and it is most of the cost.  On, each node keeps
#: its `MATCH_PRUNE_TOP_K` best partners per node class by the REGISTERED graded kernel -- the
#: chance-corrected population overlap `core/population.py::population_similarity` computes, the
#: same slots and the same weights, evaluated vectorised in numpy -- and only those pairs are
#: scored, with the same `_sig_similarity` call as before.  No bin boundary can keep or drop a
#: pair: the ranking is the graded value, so two nodes straddling a bin edge are both candidates.
#: The masses (`na`, `nb`) are unchanged, so every score is still charged on both full graphs.
#: Off, nothing below runs and every number is byte-identical.
MATCH_PRUNE_BY_CONTENT: bool = False
#: Candidates kept per node, per class.  WRITTEN BEFORE THE FIRST MEASUREMENT, and chosen on pairs
#: that are NOT in the evaluation set (see M43_REPORT.md, test 2: the share of the unpruned
#: alignment's matched pairs that survive the prune).
MATCH_PRUNE_TOP_K: int = 8

#: [M43 / 1b] THE SPARSE ALIGNMENT PATH.  The dense path builds an n x m list-of-lists (about 8.5
#: million Python entries per directional pass on a joined view-graph) even when 99 % of it is
#: zero, and every stage after it walks that rectangle.  On, the aligner takes per-row candidate
#: lists (`(column, similarity)`) and never allocates the rectangle: the assignment is solved
#: exactly per connected component of the candidate graph, the refinement visits candidates only,
#: and a zero candidate -- absent from the lists -- keeps its shipped meaning of being neither
#: evaluated nor charged.  It needs the candidate lists, so it is driven by
#: `MATCH_PRUNE_BY_CONTENT`; with that off, nothing here runs.  The placement re-scoring runs on the
#: same rows (`placement_matcher.rescore_rows`), so the shipped scorer is not skipped and the two
#: storage forms agree to the last bit (M43 item 1b, max diff 0.0 on a real pair).
MATCH_ALIGN_SPARSE: bool = False

#: [M43 / 1c] THE COARSE PLACE GATE FOR DENSE NODES.  A dense node is a site inside a place; two
#: dense sites may only be candidates once the place that OWNS one is itself a place-level content
#: candidate of the place that owns the other -- a place-then-dense gate, in graded similarity, with
#: no image-space coordinate threshold.  `m` is that place-level top-m, ranked by the same registered
#: kernel over the same populations; inside the surviving set the dense nodes keep their own
#: `MATCH_PRUNE_TOP_K`.  WRITTEN DOWN BEFORE THE FIRST MEASUREMENT (m = 24, k = 8) and chosen on
#: pairs that are not in the evaluation set.  `m <= 0` disables the gate (dense nodes then rank
#: against their whole class), so the item can be measured with and without it.
#: [M43 / 1c, MEASURED] The gate as first written (m = 24) was LOSY and is therefore OFF by
#: default: on six tuning pairs, tie-aware survival of the unpruned mapping fall from 1.000
#: (gate off) to 0.823-0.951 (m = 24), 0.875-0.962 (m = 64), 0.919-0.973 (m = 128), and the
#: score falls 8-20 % while the pair takes the same time (10.2-13.2 s against 10.8-14.0 s).
#: The rule and its code stay, so the item is measurable; 0 disables it.
MATCH_PRUNE_DENSE_TOP_M: int = 0

#: [M43 / 2a] THE CLASSES THAT LEAVE THE VIEW-GRAPH.  Four of the six no-population classes carry
#: no registered population, so the content kernel that ranks every other node cannot rank them and
#: they can only be matched by the signature fallback: Onset (1 node per view), the COLOR_LEGACY
#: raw-RGB bins (every `Color` node on the joined graph carries relation `COLOR_RAW_RGB` and none
#: has a population), Position and Boundary.  EMPTY BY DEFAULT -- the code that builds them stays
#: in the tree, and dropping them is a parameter, so the item is measured with and without them.
VIEWGRAPH_DROP_CLASSES: Tuple[str, ...] = ()
#: [M56 / PART 1] WHICH OBJECTIVE THE MATCHER SHIPS.
#:
#: ``"chance_corrected"`` is the objective rebuilt in ``matching/objective.py``: the aligner
#: searches a per-lens-class null-corrected similarity grid; null-or-worse pairs are exact zero and
#: remain unmatched. The score reports query-node, stored-node, one symmetric edge-coverage term,
#: and per-place dense content. It combines measured terms by arithmetic mean (zero counts; None is
#: omitted). No raw candidate edge count is a linear score term. Keep it off default until the
#: failure/control plus CLOSE-D comparison set establishes a win.
#:
#: ``"pooled_dice"`` is the existing M54 baseline formula
#: ``2*(node_credit + w*edge_credit)/(|A|+|B|+|E_A|+|E_B|)``. It is retained as the NAMED arm for
#: reproducing old results. ``MATCH_EDGE_WEIGHT`` is read by that arm alone.
#:
#: [M58 / PART 5 -- THE PRE-REGISTERED RULE FIRED, AND THIS IS THE MEASUREMENT IT FIRED ON]
#: The rule was stated in this very comment before the M58 read ran: "the default changes only
#: after a strict win".  The strict win is measured on the FRESH population, B0 excluded (R6; at
#: gap 0 the stored view IS the query view, so it is a labelled leakage column only):
#:
#:     arm            top-1 (n=32)   AUC      B2     B3     B4     B5    B0 (leak)
#:     chance_m57       0.6250      0.8839   .750   .625   .500   .625   1.0000
#:     pooled_dice      0.28125     0.7009   .500   .125   .250   .250   1.0000
#:
#: and the paired per-query delta (chance_m57 - pooled_dice) on top-1 is
#:
#:     +0.34375   bootstrap CI [+0.15625, +0.53125]   n=32
#:
#: The CI excludes zero, the sign holds in every non-leak bin, and the margin is not close.  So the
#: default is now ``"chance_corrected"``.
#:
#: [M60 / PART 1b -- STATUS OF THIS EVIDENCE: DEVELOPMENT, NOT CONFIRMATION]  The paragraph above
#: said "a SINGLE LOOK: FRESH has been read once".  That was wrong: FRESH was read SEVERAL times
#: across sessions, and the scorer is deterministic, so every read agreed to the digit.  Repeated
#: reading is precisely what a confirmation read exists to prevent.  The numbers above are
#: therefore a DEVELOPMENT result on 8 query objects x 4 views, one stored view, ranked among 8
#: same-class instances (chance 1/8 = 0.1250).
#:
#: They are enough to carry ``"chance_corrected"`` forward as the final settled CANDIDATE.  They are
#: NOT a confirmation.  The confirmation is spent once, whole, on the untouched universe
#: FINAL \ DEV \ FRESH \ reserved-null-objects (M60 PART 9), with the rule and its consequence --
#: "if the object-clustered CI includes zero, this default returns to pooled_dice" -- committed and
#: pushed BEFORE that read launches.
MATCH_OBJECTIVE: str = "chance_corrected"
# Weight of the relational term in the combined fuzzy score (the node term is
# 1 - this). This is a blend weight, NOT the removed 0.85 additive floor.
#: [M56] Read by the ``"pooled_dice"`` baseline arm only; the candidate ``"chance_corrected"``
#: objective combines its measured terms by arithmetic mean and declares no blend weight.
MATCH_EDGE_WEIGHT = 0.5
# [B3] Edge-weight credit mode.  When True, a matched edge pair credits
# min(weight on A's side, weight on B's side) in the NUMERATOR and the raw
# weights in the DENOMINATORS (a weak edge observed on both sides earns the
# weaker weight; the mass is the sum of the raw weights, not the count).
# When False the historical unit-count credit/mass is used.  Switchable per
# arm without touching the other pins.
MATCH_EDGE_MIN_CREDIT: bool = False
# [TUNE / DENOMINATOR] How the pooled score charges edges it did not preserve.
#   "all"       -- every edge on both sides (the historical denominator)
#   "checkable" -- edges with BOTH endpoints mapped, per side, then min
#   "per_side"  -- per-side checkable masses, symmetrized by their sum
# The historical value is "all"; the tuning grid measures the others.
MATCH_EDGE_DENOMINATOR_MODE: str = "all"
# [TUNE / DENOMINATOR] Coverage exponent gamma applied to the edge mass.
# 1.0 = the full linear penalty; < 1 makes an unmatched edge's penalty
# sublinear (gamma = 0 removes the edge denominator entirely).
MATCH_COVERAGE_EXPONENT_GAMMA: float = 1.0
# [TUNE / EDGES] When a presence-only relation has no measured graded axes,
# credit the categorical agreement by the FRACTION of identity axes that
# agree rather than a binary 1.0/0.0. Only read when
# MATCH_PRESENCE_ONLY_EDGES_ARE_NOT_EVIDENCE is on (default off).
MATCH_CATEGORICAL_AGREEMENT_GRADED: bool = True
# Null-calibrated mass + floor-free conjunction in the live evidence path.
# When True, evidence_score calibrates the node coverage against the null and
# uses conjunction() with floor 0.0 (the historical 0.85 floor is retired).
MATCH_NULL_CALIBRATED = True
# Minimum support weight for a consensus edge to be kept (no invented edges).
MATCH_MIN_CONSENSUS_SUPPORT = 0.5
# Best-first extension search budgets.
MATCH_SEARCH_MAX_EXPANSIONS = 4096
MATCH_SEARCH_MAX_OPS = 200000

# [STEP F / TOLERANT GRADED CHANNELS] Two opt-in tolerance readings of the
# NODE similarity, applied AFTER the tree's own TypedSignature.similarity.
# Both default OFF; with both off _sig_similarity / _sig_sim are BIT-IDENTICAL
# to the previous behaviour (pinned by tests).
#
# MATCH_NEIGHBOR_BIN_CREDIT: a pair whose quantized tuples differ on exactly
# ONE axis by exactly ONE bin (categorical class_/relation still exact) is
# floored at 0.5 instead of the raw Gaussian value.  Rationale: the live
# corpus's identity changes are dominated by single-bin drift (STEP 1: 294 of
# 1540 identity-changed pairs moved quantized[1] by one bin; 127 moved
# quantized[0]).
MATCH_NEIGHBOR_BIN_CREDIT: bool = False
#
# MATCH_POPULATION_EMD: when both signatures carry non-empty population
# vectors of equal arity (the CONTENT lenses: CONTOUR_PEAK, ContourFragment,
# EndStopped, Contour, CurveComplex, ...), read them with the earth-mover
# distance of matching/population_distance.py (per-vector linear AxisUnit,
# one-bin sigma, absence-neutral) and floor the similarity at that reading.
# Rationale: 23.5% of true pairs at +2px change ONLY the population channel;
# a one-bin transport costs a fraction of a bin, not a full-bin mismatch.
MATCH_POPULATION_EMD: bool = False

# -----------------------------------------------------------------------------
# GAP-CLOSURE matcher evidence switches (handoff 2026-11; see
# diagnostics/REPORT.md). Each one is a general matcher behaviour -- none
# names or reads a benchmark. They exist so every change can be A/B-measured
# in one tree and so a reddened pin is answered by one line, not a file revert.
# -----------------------------------------------------------------------------
# [F6 / PHASE 1] polymorphic_edge_similarity: two corresponding edges of the
# SAME relational predicate that BOTH carry no EdgeParams (topology-only edge
# types, e.g. TOPOLOGY / DEGREE) are a structural match and read 1.0. The
# function's own BLACK-HOLE comment asked for this; the code returned 0.0 on
# both branches, so a topology-only core edge could never be matched. False =
# the historical strict 0.0. A pair with params on ONE side only stays 0.0
# under either setting (a missing measurement is not a perfect one). Only
# callers that pass `edge_types` (the live matcher, memory/cores.py) are
# affected.
EDGE_UNPARAMETERISED_STRUCTURAL_MATCH: bool = True
# [D1] evidence_score: a credited node pair earns
#     GESTALT_LENS_BOOST * node_weight * signature_similarity
# instead of the full GESTALT_LENS_BOOST * node_weight for any pair whose
# similarity is merely positive. False = the historical binary credit.
# Scope: evidence_score only. mcs_score / mcs_similarity keep binary mass:
# they feed containment and fusion gates (THETA_FUSE, mcs_contained, _classify)
# whose thresholds are calibrated on it.
EVIDENCE_GRADED_NODE_CREDIT: bool = True
# [D3] evidence_score: the terms that read BOTH sides of the match. Empty =
# the historical score, in which every term is a fraction of the CORE and
# nothing asks how much of the QUERY the core explains. Any of
#     "node"      (q_matched + c_matched) / (q_total + c_total)
#     "relation"  (core-side sim sum + query-side sim sum)
#                 / (verifiable core edges + verifiable query edges)
#     "absence"   (uncovered core edges + uncovered query edges)
#                 / (core edges + query edges)
# -- the balanced form mcs_similarity and matching/fuzzy.py already use. An
# edgeless core keeps its vacuous relational reading in every setting.
# CHANGES THE ABSOLUTE SCALE of the score wherever the query is much larger
# than the core: thresholds calibrated on the one-sided score
# (THETA_EVIDENCE_POS, per-class thresholds) must be re-read before any
# non-empty value is used as a default.
EVIDENCE_QUERY_SIDE_TERMS: Tuple[str, ...] = ()
# [PHASE 4 / EDGE HONESTY] EdgeParams.similarity / polymorphic_edge_similarity:
# a pair of edge parameters with NO slot measured on both sides is not a
# comparison and reads 0.0. Historically an all-UNKNOWN pair read 0.2, a
# differing pair with no common measured slot read 1.0, and the cross-schema
# mean counted every unmeasured shared axis as a perfect agreement.
# False = those floors.
EDGE_UNMEASURED_IS_NOT_EVIDENCE: bool = True
# [NULL CALIBRATION] evidence_score: node coverage is read as evidence ABOVE
# CHANCE, with the null and the map of matching/calibration.py:
#     node term = clamp((N - N0) / (1 - N0), 0, 1), and 0 when N0 >= 1
# N0 is the coverage a RANDOM PAIRING inside each lens type would earn under
# the live credit rule: a pair's expected credit is the mean of that lens
# type's candidate similarity matrix (NullModel.from_matrix), weighted by the
# same boost x node-weight masses as N, over the side(s) N reads.
# MATCH_NULL_CALIBRATED (above) only removes the 0.85 conjunction floor; this
# is the node-coverage calibration its comment describes.
# CHANGES THE ABSOLUTE SCALE of the score (every threshold calibrated on the
# uncalibrated score must be re-read), and a graph whose nodes are
# interchangeable inside every lens type scores 0 against itself.
EVIDENCE_NODE_NULL_CALIBRATED: bool = False
# [MIXTURE REVERSAL] memory/cores.py edge loops (mcs_score, mcs_similarity,
# evidence_score): an undirected edge read AGAINST its stored direction has
# its parameters reversed. reverse_edge_params returns anything that is not
# an EdgeParams unchanged, so an EdgeParamsMixture was read backwards with
# its prototypes NOT reversed, and the same edge pair got two different
# similarities from its two ends. True = a mixture is reversed with its own
# flipped_copy(), as matching/structural_similarity.py already does; a
# single-prototype mixture then reads exactly as its plain prototype.
# False = the historical reading. Only a mixture that a reversal changes is
# affected. The loop is SHARED with the containment and fusion scores: their
# values move wherever such a mixture is matched against its stored
# direction, and consolidated cores hold more of them than single-view
# graphs -- re-read THETA_FUSE / mcs_contained / _classify under either
# value before relying on it.
EDGE_REVERSE_FLIPS_MIXTURE: bool = True
# [EXACT ASSIGNMENT] matching/structural_similarity.py
# _max_weight_bipartite_matching (the node correspondence of mcs_score,
# mcs_similarity and evidence_score; also the consolidator, the structural
# similarity and the seed of the global alignment): solve the maximum-weight
# assignment EXACTLY (scipy.optimize.linear_sum_assignment) instead of the
# per-row top-8 sparse greedy + 2-opt. The approximation left a node
# unmatched while a partner with a positive weight was still free, returned
# a different correspondence for (Q, C) than for (C, Q), and did not reach
# the maximum weight. False = the historical approximation. The weights are
# untouched; only WHO is paired changes -- every gate calibrated on scores
# of the approximate correspondence must be re-read under either value.
MATCH_ASSIGNMENT_EXACT: bool = True
# [SIGNATURE MATRIX IN BLOCKS] memory/cores.py _mcs_accumulate (and the dark
# _global_correspondence): build the node-similarity matrix of the
# correspondence with matching/signature_matrix.py -- the population branch
# of TypedSignature.similarity and the bins path of its Gaussian kernel,
# evaluated for a whole block with numpy, the SAME floating-point
# operations in the SAME order -- instead of one Python call per pair. The
# same switch governs the anchor spacing of the redundancy-aware edge mass
# (memory/cores.py _median_positive_nn): nearest neighbours found with
# numpy, the distance itself still math.hypot. A performance change ONLY:
# both must agree with the Python loops bit for bit on every value
# (pinned), so no weight, correspondence or score moves. Blocks too small
# to pay for the numpy calls are left to the loops. False = the loops.
MATCH_SIGNATURE_MATRIX_BLOCKS: bool = True
# [P4b / THE COUNT KEPT APART FROM THE PHYSICS] evidence_score: the
# relational term reads PRESENCE x PHYSICS instead of one mean similarity.
#   presence  verifiable edges that have a counterpart / verifiable edges --
#             a count; every relation is in it, the membership flags and
#             the parameter-less relations included
#   physics   mean similarity over the present pairs that have a GRADED axis
#             measured on both sides (core/schema.py edge_graded_axes); 1.0
#             when none has (nothing measured, nothing contradicted)
# Today a membership flag (CONTOUR_ORIENTATION, REGION_CONTENT,
# JUNCTION_ORIENTATION: a literal containment = 1.0 the unit table declares
# an index-only lookup key) and a parameter-less pair enter the mean at
# exactly 1.0 -- a count read as a perfect measurement. Where every such
# pair reads 1.0 (always, under EDGE_UNMEASURED_IS_NOT_EVIDENCE) the term
# can only stay or fall. Under EVIDENCE_QUERY_SIDE_TERMS "relation" both factors are
# summed over the two sides; the EVIDENCE_ONLY_EDGES branch (RULE B16) is
# untouched. False = the historical mean.
EVIDENCE_RELATION_COUNT_APART: bool = False
# ------------------------------------------------------------------
# [PHASE 2] THE NEW FLAGS.  Every one of them defaults to the
# HISTORICAL behaviour, so the overlay loads without changing a
# single number; each is an arm, selected by a pre-registered rule.
#
# MATCH_EDGE_MASS_CONTAINMENT (B3): the matched edge mass may not
#   exceed the edge mass it was drawn from (the facilitation
#   (1+log2(n+1)) multiplies the numerator only, so the ratio can
#   exceed 1 and the score's own min(1.0, ...) hides it).
# MATCH_SKIP_INCOMPARABLE_RELATIONS (B7): a relation with no common
#   ontology is INCOMPARABLE, not contradictory: it is skipped from
#   the numerator AND the denominator.
# MATCH_KEEP_HIERARCHY_MEMBERS (P0): the hierarchy step keeps the
#   member node (additive, not subtractive).
# MATCH_TEMPLATE_MEDIAN_EXEMPLAR (D5): the template is built in the
#   MEDIAN exemplar's space, not the smallest.
# MATCH_CONSENSUS_COUNT_ABSTENTIONS (D7): an exemplar that did not
#   fill a slot is an ABSTENTION: it stays in the denominator.
MATCH_EDGE_MASS_CONTAINMENT: bool = False
MATCH_SKIP_INCOMPARABLE_RELATIONS: bool = False
MATCH_KEEP_HIERARCHY_MEMBERS: bool = False
MATCH_TEMPLATE_MEDIAN_EXEMPLAR: bool = False
MATCH_CONSENSUS_COUNT_ABSTENTIONS: bool = False
# ------------------------------------------------------------------
# [PHASE 3] THE NEW FLAGS.  Both default to the HISTORICAL behaviour,
# so the series applies without changing a single number; each is an
# arm, selected by a pre-registered rule.
#
# MATCH_PRESENCE_ONLY_EDGES_ARE_NOT_EVIDENCE (I5): a matched relation
#   with NO measured axes on either side is the TOPOLOGICAL fact that
#   the relation exists on both sides -- a membership flag, a
#   parameter-less predicate -- and the tree's own rule says that is "a
#   count", not physics (core/schema.py::edge_graded_axes: "0 means the
#   pair has no physics to read").  The joint matcher credited such an
#   edge a FULL unit of evidence anyway.  With the flag ON, a
#   presence-only edge earns no credit, and the two edges it spans
#   leave the denominator (they can never earn anything, so they must
#   not dilute the ones that can).
#
# MATCH_SEPARATE_TERM_NORMALIZATION (the density arm): the balanced
#   score's denominator pooled the nodes AND the edges of both sides,
#   so a held-out graph with many edges diluted the score of EVERY
#   reference (measured on the ETH-80 class matrix: the column mean
#   correlates -0.995 with the held-out edge count; the column spread
#   0.2055 against a raw diagonal advantage of 0.0565).  With the flag
#   ON, the node term and the edge term are normalized by their OWN
#   masses and combined with MATCH_EDGE_WEIGHT, so neither term can
#   dominate the other.  THIS IS A DESIGN DECISION, not a defect
#   repair: it is measured as an arm and the numbers are reported.
MATCH_PRESENCE_ONLY_EDGES_ARE_NOT_EVIDENCE: bool = False
MATCH_SEPARATE_TERM_NORMALIZATION: bool = False

# ============================================================================
# [PLACEMENT] Correspondence decided by WHERE a node sits, not by what it is.
# ============================================================================
# An edge u->v says "v sits THERE relative to u", carried in u's OWN frame:
# a signed direction over the full 2*pi measured from u's CONTINUOUS
# orientation, a distance in u's scale units, and a scale ratio
# (matching/placement.py).  Mapping u->u' is supported when v' sits where the
# edge says, measured in u''s own frame -- never in image coordinates.
#
# NO CHECKABLE EDGES = NO CREDIT AND NO PENALTY: an edge whose neighbour is
# unmapped, or whose endpoints carry no measurable frame, leaves both the
# numerator and the denominator.  Presence is never rewarded.
#
# EVERY FLAG BELOW IS DARK (False / None) until Part 6 names one arm.
# These are in `_FRONTEND_SWITCHES` (eth80_frontend.py), so a graph built
# under one setting can never be served from the cache under another.
# ----------------------------------------------------------------------------
# Build the payload and attach it to the graph (Part 2).
PLACEMENT_PAYLOAD_ENABLED: bool = False
# Let placement support modify node similarity in assignment (Part 3).
PLACEMENT_SCORER_ENABLED: bool = False
# Gate placement use on a TRUTH-FREE quantity (the similarity margin, Part 4).
PLACEMENT_GATE_ENABLED: bool = False
#: ONE pre-stated weight; no sweep (Part 4).  The modifier is
#: ``sim * (1 + w * (support - 0.5))`` with support in [0, 1], so it can never
#: more than halve or 1.5x a similarity, and it is neutral at support = 0.5.
PLACEMENT_WEIGHT: float = 0.25
#: The frozen residual tolerance in scale units (Part 3).  None means "read
#: the frozen table written by Topology/placement_tolerance.py"; a number
#: overrides it and is reported as an override.
PLACEMENT_TOLERANCE: Optional[float] = None
#: Cap on ONE neighbour's contribution to a node's support (Part 3).
PLACEMENT_MAX_NEIGHBOUR_CREDIT: float = 1.0
#: Support is a bounded function of residual/tolerance.  Gaussian with this
#: width, truncated at 3 sigma; support is exactly 0 beyond it.
PLACEMENT_SUPPORT_SIGMA: float = 1.0

# ---------------------------------------------------------------------------
# [MISSION 14 / AUDIT] THE PAYLOAD BUILDER'S OWN SWITCHES.  Until now these six
# were read by `matching/placement_edges.build_edges` through `_param(name,
# default)` and were declared NOWHERE: `getattr(P, name, default)` always fell
# through to the hard-coded default, so no run config or `PERCEPT_SET` override
# could move them, and -- because they were absent from
# `eth80_frontend._FRONTEND_SWITCHES` -- a graph cached under one value was
# served under another.  That is the identical hole Mission 8 found for
# `FE_PLACE_LAYER` ("a step-5 run with the flags OFF was served the flags-ON
# graphs"), still open on the payload path: `PLACEMENT_COLLAPSE_PLACES` changes
# which nodes are endpoints, so two runs must never share a cached graph across
# it.
#
# The declared defaults are EXACTLY the fallbacks `build_edges` already used, so
# the default graph is byte-identical; the only change is that the values now
# exist as parameters and key the cache.
#: One representative per SITE on the payload's endpoints (Mission 5 stage 2).
PLACEMENT_COLLAPSE_PLACES: bool = False
#: The site grid of that collapse, in pixels.
PLACEMENT_PLACE_GRID_PX: float = 1.0
#: Endpoint whitelist (Mission 7 step 2).  Empty = no restriction.
PLACEMENT_ENDPOINT_LENSES: Tuple[str, ...] = ()
#: Endpoint blacklist (stage 2a (i)).  Empty = no restriction.
PLACEMENT_EXCLUDE_LENSES: Tuple[str, ...] = ()
#: A placement edge must CROSS the ridge, not run along it (stage 2a (ii)).
PLACEMENT_RIDGE_ACROSS_ONLY: bool = False
#: The across-ness that counts as "crossing" (cosine of the frame difference).
PLACEMENT_RIDGE_ACROSS_MIN: float = 0.5
# [P4b] core/schema.py edge_measured_axes (the n of the edge-mass
# facilitation f(n) = 1 + log2(n + 1) in mcs_score / mcs_similarity): a slot
# the unit table declares a categorical LOOKUP KEY is not a measured axis.
# Today the three membership flags and OCCLUSION.source count as one,
# against the function's own contract ("categorical gates are not graded
# axes"), because EDGE_SCHEMAS declares them linear. False = the historical
# count. evidence_score does not read this mass: it moves the containment
# and fusion scores only -- re-read their gates before turning it on.
EDGE_LOOKUP_KEY_IS_NOT_A_MEASURED_AXIS: bool = False
# [D2 PREREQUISITES] matching/alignment.py global_consistency_alignment:
# MATCH_ALIGN_MAX_PAIR_EVALS is the budget "for the refinement". The seed's
# similarity matrix was charged to it when the function built the matrix and
# not when the caller supplied it, so the route the matcher uses returned
# the UNREFINED seed on any pair with more candidate pairs than the budget.
# True: the seed is never charged, and a candidate of similarity 0 (whose
# weight is 0 whatever its relational agreement) is neither evaluated nor
# charged. False = the historical accounting. Dark path only
# (MATCH_GLOBAL_CONSISTENCY_ENABLED).
MATCH_ALIGN_BUDGET_REFINEMENT_ONLY: bool = True
# [D2 PREREQUISITES] memory/cores.py _global_correspondence: weigh the
# candidates of the global alignment by signature similarity x the
# anchor-position factor -- the weight of the live per-lens-type
# correspondence -- instead of signature similarity alone. False = as built.
# Dark path only; exists so that turning the global alignment on can change
# ONE thing (the relational refinement) instead of two.
MATCH_GLOBAL_ANCHOR_PRIOR: bool = False
# [SPECIFICITY CAP, SAME SCHEMA] core/schema.py polymorphic_edge_similarity:
# apply the [P2] matching-time specificity cap (edge_match_weight: 0.282 for
# CO_LOCATED, 0.576 for CONTOUR_ORIENTATION, ...) to a SAME-schema pair of
# generic proximity edges. As built the cap sits in the cross-schema branch
# only, and no generic class has a cross-schema partner: it never acts in
# the matcher, although the schema documents it as the matching-time cap.
# DARK and not to be flipped on a benchmark here: the [U32] note on
# _effective_edge_weights records that deflating the low-information mass
# inverted the winner where it was tried. False = as built.
EDGE_SPECIFICITY_CAP_SAME_SCHEMA: bool = False

# =============================================================================
# LOCOMOTION BRIDGE & ANCHOR FALLBACK
# =============================================================================
# Maximum anchor distance (Euclidean, metres/cells) at which the UtilityEngine's
# targeted anchor fallback may hand the reflex a direction proposal. Beyond it
# the concept is "far away" and the AEM locomotion bridge must be used instead,
# so a distant anchor cannot masquerade as a valid terminal affordance.

ANCHOR_FALLBACK_MAX_DIST = 1.5

# =============================================================================
# 21. EXECUTOR
# =============================================================================
# §7.8.

N_EDGE = 5  # Minimum edge mass for traversability
EDGE_COST = 1.0  # Unit cost
# [STAGE 7 / PHASE 7] DEAD: declared, read NOWHERE in the tree (grep of
# every .py outside parameters/).  Kept, not deleted: this tree is an
# EXPORT checkout, so a reader may live in the unexported original, and a
# deleted constant would turn that read into a NameError.  Nothing in this
# repository reads it; if you are here because you need it, it was never
# wired.
MASS_TIEBREAKER = True  # Prefer higher total mass among equal-cost
MAX_EXPANSIONS = 10000  # A* expansion bound
THETA_TARGET_CONTAINMENT = 0.95

# =============================================================================
# 22. PREDICTION
# =============================================================================
# §8.8. W_CONFIRM, MAX_PENDING, MAX_SURPRISE_QUEUE, MAX_SURPRISE_PER_STEP,
# ETA_SURPRISE, ETA_CF_SURPRISE, THETA_PROTO_EF, TAU_PROTO_DECAY,
# N_PROTO_MAX_EBAF are defined in earlier sections.

GAMMA_CF = 0.99  # Counterfactual decay per step
RHO_SMOOTH = 0.9  # EMA for smoothed causal probabilities
N_CF_MIN = 5.0
C_HYST = 0.5

# [Batch D1] Tiered necessity commit (§8.3.3). N_cf = min(C_opp, C_opp_not)
# grows only as fast as the action is executed: a sparse/one-shot effect
# (rooms toggles fire ~26x per 2000 steps; the tool's effects are
# one-shot) never reaches N_CF_MIN = 5 within an episode, so H_nec could
# never be 1 and no binding was ever committed -- even when a single
# execution produced decisive contrast evidence. The commit point is now
# THETA_CF_COMMIT; the required contrast then ramps with
# sqrt((N_cf - THETA_CF_COMMIT) / (N_CF_MIN - THETA_CF_COMMIT)) from
# THETA_CONTRAST_COMMIT to THETA_CONTRAST_STABLE, so:
#   * 1-2 confirmations commit only against an unambiguous contrast;
#   * at N_cf >= N_CF_MIN the criterion is the historical
#     THETA_CONTRAST_STABLE reading (Gate_bind / Gate_undo still demand
#     N_cf >= N_CF_MIN, unchanged).
# Recalibrate THETA_CF_COMMIT upward if the 2000-step watch shows
# spurious commits (weak links entering the library).
THETA_CF_COMMIT = 0.50
THETA_CONTRAST_COMMIT = 0.30
THETA_CONTRAST_STABLE = 0.40

# [Batch D1b] Deferred causal-binding re-attribution (design draft §4).
#   W_REATTRIB     — steps a VOID entry (rise buffered with cid=None
#                    because no causal concept was ACTIVE to claim it)
#                    stays claimable. Measured need on tool: claim window
#                    [62, 76] = 15-17 steps; 60 caps memory with wide
#                    margin. Do NOT extend beyond 60 without a fresh
#                    measurement.
#   W_HOMED_TTL    — steps a homed-but-uncommitted triple waits for H_nec
#                    before the claim is released (its own clock, not the
#                    void clock).
#   K_REATTRIB_MAX — per-step cap on homing claims; bounds the
#                    O(voids x onsetting) scan (deterministic FIFO —
#                    oldest voids homed first).
W_REATTRIB = 60
W_HOMED_TTL = 20
K_REATTRIB_MAX = 16

KAPPA_REL = 0.05  # Transfer reliability EMA rate
W_VALIDATION = 20  # Transfer prediction horizon
W_STALE = 100  # Pending staleness pruning
THETA_SURPRISE = 0.4  # Alarm threshold

# -----------------------------------------------------------------------------
# 22.1 CAUSAL COUNTERFACTUAL HYSTERESIS GATES (§8.3.3)
# -----------------------------------------------------------------------------
# Single source of truth for the necessity-gate hysteresis constants.
# (N_CF_MIN itself is declared in Section 22 above; not duplicated here.)

BAR_DP_ENTER_THRESHOLD = 0.40
BAR_P_A_ENTER_THRESHOLD = 0.60
BAR_P_NOT_A_ENTER_THRESHOLD = 0.20
C_HYST_NECESSITY = 0.5
EPS_HYST_NEC_MIN = 0.02
EPS_HYST_NEC_MAX = 0.20

# =============================================================================
# 23. UTILITY ENGINE (v30 §2.20)
# =============================================================================
# §2.20.3 is a CLOSED FORM: U_raw = U_cap·[Σ ŵᵢ·Normᵢ + ŵ_persist·PlanPersist
# − stay_discount(a_null)] − η_conflict·Conflict. The weights below are the
# full set of constitutional utility constants. (The former "§23.1 formula
# coefficients" — reversal penalty, plan bonus, orient gain, destination
# richness, adaptive inertia — had no blueprint basis and were removed as
# drift. The stay discount is REINSTATED by auditor ruling R5 §2.4 at its
# standard v30 value/placement: it is the constitutional bias against the
# §2.6 null action, ensuring exploratory movement always beats passive
# idling when every other utility source is tied at zero.)

U_CAP = 50.0
# v30 §23.1 standard stay discount (auditor ruling R5 §2.4). Applied inside
# the U_cap bracket for exactly the constitutional no-op class (a_null:
# None/"null"/"stay", §2.6 — primitives.is_noop_action), never by env action
# names. Effective magnitude U_STAY_DISCOUNT × U_cap = 5.0 utility points,
# strictly above the maximum a targetless action can score at a zero tie
# (w6·MotorNorm·U_cap/W_total ≤ 0.4·50/4.1 ≈ 4.88): idling is a last resort
# while goal/frontier-driven utilities (≫ 0.1 in bracket terms) keep full
# weight — no hard bypass, no forced action.
U_STAY_DISCOUNT = 0.10
OMEGA_PROBE = 100.0
ETA_PLAN_PERSIST = 0.1
SIGMA_NOISE = 0.01
W_FERT = 1.0
W_ABSTRACT = 0.8
W_REAL = 0.7
W_PROTECT = 0.6
W_CONSOL = 0.5
W_MOTOR = 0.4

# v30 §2.1.12 — action selection and utilities (single source of truth).
ETA_LAYER = 0.1            # η_layer abstraction bias
M_LAYER_MAX = 2.0          # M_layer^max abstraction multiplier cap
THETA_ABSTRACT = 0.1       # θ_abstract (FertNorm floor for goal proposals)
ETA_HYSTERESIS = 0.1       # η_hysteresis plan-switch hysteresis
ETA_FATIGUE = 0.1          # η_fatigue probe fatigue weight
ETA_FATIGUE_DECAY = 0.95   # η_fatigueDecay
TAU_MEANING = 200          # τ_meaning meaningful-child window
XI_ATTEMPT = 1.0           # ξ_attempt motor attempt weight
XI_ENTROPY = 0.5           # ξ_entropy motor entropy weight
ETA_CONFLICT = 5.0         # η_conflict soft conflict penalty
TAU_PROVISIONAL = 500      # τ_provisional provisional ratification timeout
# [H.4b.6] Matcher calibration. The sparse greedy + 2-opt matcher (H.4b)
# scores systematically lower than the historical Hungarian because the
# greedy phase can leave some high-mass nodes unmatched. The following
# drop was measured by H.4b.5 on the ETH-80 9-image battery:
#
#   weighted mean drop = -0.0004  (greedy minus Hungarian; NEGATIVE means
#   the new matcher scored marginally HIGHER, not lower -- the Gestalt
#   boost is active on both arms per PF-8, and the per-lens-type matrices
#   are small enough that greedy loses almost no mass there)
#
# Template-construction thresholds (THETA_SIM, THETA_SIM_CONSENSUS) are
# recalibrated by this drop so that template nodes that would have
# entered under Hungarian still enter under greedy. At 4 decimals the
# recalibration is a no-op (0.7000 -> 0.7004); it is applied as specified
# rather than special-cased, and the stop trigger (drop > 0.20) is not met.
#
# NOTE: THETA_CONTAINMENT and THETA_MCS_BY_FAMILY (core classification
# and Mapper retrieval gates) are NOT recalibrated here. If the harness
# run after this change shows reduced full_identities_fired, those
# thresholds require a follow-up calibration.
_MATCHER_SCORE_DROP: float = -0.0004  # from H.4b.5 weighted mean drop

_OLD_THETA_SIM = 0.7
THETA_SIM = max(0.1, _OLD_THETA_SIM - _MATCHER_SCORE_DROP)   # θ_sim signature similarity threshold
THETA_EXPLORATION = 0.2    # θ_exploration frontier potential threshold
KAPPA_PROTECT = 1.0        # κ_protect consolidation protection weight
PHI_MAX = 1e6              # Φ_max structural potential cap
THETA_DOMINANCE = 0.8      # θ_dominance edge dominance threshold
N_OUTCOME_MAX = 10         # N_outcomeMax max tracked outcomes per edge
KAPPA_EMA = 0.05           # κ_ema spawn-rate EMA rate (§2.20.2)
RHO_SPAWN_STAR_DEFAULT = 0.2  # ρ_spawn* default (env-scaled per v30 §2.1.16)

# --- Frontier-gated goal proposal (cures compulsive re-visitation) ---
# [Drive Remediation Phase 0 / Strategic Fix 1] §2.20.1 goal-subset gate:
# a causal goal concept is proposed only if pursuing it can REACH
# unexplored territory (Φ > THETA_FRONTIER within FRONTIER_HORIZON AEM
# hops of one of its post/enabling states). Reachability — not the local
# post-state Φ alone — so the concept reactivates when the world changes
# (e.g. a door closes and re-opening unlocks new territory).
THETA_FRONTIER = 0.15      # Phi threshold: state counts as "unexplored territory"
# [Batch 4 / P1-2] Homeostatic lower bound for THETA_FRONTIER.
# Frozen at 0.10 after the four-way isolation run: θ = 0.10 pins to the
# safe trajectory (rooms 425). θ = 0.02 admits low-Φ goals and fails
# (rooms stalls at (7,5)). θ = 0.0734 (the live controller's equilibrium)
# also fails — the controller was overshooting into the harmful band.
# See futurework3.md, "Frontier Gate Homeostasis — Partially Resolved".
THETA_FRONTIER_FLOOR = 0.10

THETA_FRONTIER_MAX = 0.40
KAPPA_EMA_FRONTIER = 0.05      # EMA smoothing rate
KAPPA_FRONTIER = 0.05          # theta update rate
RHO_GOAL_TARGET = 0.30         # target pool occupancy
# [Patch L1a] Force-refresh period for the cached frontier-reachability
# gate: bounds staleness from Phi decay so exhausted goals cannot creep
# back in between AEM-growth invalidations.
FRONTIER_CACHE_TTL = 8     # steps before frontier cache is force-refreshed (Phi decay guard)
FRONTIER_HORIZON = 6       # max AEM hops to search for frontier from a post-state
K_PLAN_SCAN = 30           # [L2 REVERTED] trim to 15 was NOT behavior-
                           # preserving: rooms late-game has >15 gated causal
                           # concepts, so the pool content changed and the
                           # solve step moved 329 -> 583 (measured). Phase-0
                           # mandate: latency patches must not change which
                           # actions are selected. Scan depth restored; the
                           # L1 strict-topology cache carries the latency win.
                           # scan this many top-EF concepts before frontier filtering

# --- Fertility-to-locomotion inheritance ---
# [Drive Remediation Phase 0 / Strategic Fix 2] Actions that reduce the AEM
# geodesic distance toward a high-EF goal concept's enabling states earn an
# additive utility bonus (fert_norm × approach_gain × W_FERT_INHERIT).
# Replaces the reflex as the approach mechanism for conceptual goals
# (Strategic Fix 3 decouples the reflex from abstract locomotion).
W_FERT_INHERIT = 0.5       # utility weight for approaching a high-EF concept
FERT_INHERIT_TOP_K = 4     # only inherit from the K strongest active goal concepts

# v30 §2.1.9 — structural potential map (§2.19 update rule).
ETA_DECAY = 0.95           # η_decay potential decay
EPS_EDGE = 0.1             # ε_edge new confirmed edge bonus
NU_NOVEL = 0.2             # ν_novel novelty potential weight
OMEGA_FRONTIER = 0.5       # ω frontier weight
THETA_CLEANUP = 0.01       # θ_cleanup potential cleanup threshold
N_POT_MAX = 10000          # N_potMax max potential entries

# =============================================================================
# 24. INNATE REFLEX & KINEMATIC SALIENCE (12_Update §2.3–§2.5, 13_Update §6–§7)
# =============================================================================

REFLEX_ALPHA_P = 0.20
REFLEX_ETA_DEAD = 1e-6
REFLEX_EPS_M = 1e-9
REFLEX_L_REF = 1.0
REFLEX_K_DIR_MAX = 2
REFLEX_DELTA_RANK = 0.05
REFLEX_T_RETAIN = 10
REFLEX_V_BASE = 1.0
REFLEX_KAPPA_V = 0.001
REFLEX_EPS_V = 1e-9
REFLEX_V_MAX = 1e3
REFLEX_R_ENV_MIN = 1.0
REFLEX_M_EXP = 50.0
REFLEX_W_D = 0.30
REFLEX_W_V = 0.30
REFLEX_W_C = 0.25
REFLEX_W_N = 0.15
REFLEX_V0 = 0.15
REFLEX_THETA_G = 0.25
REFLEX_DELTA_HYST = 0.05
REFLEX_BETA_G = 10.0
REFLEX_GAMMA_MIN = 0.60
REFLEX_KAPPA_C = 0.10
REFLEX_T_DWELL = 2
REFLEX_BETA_VEL = 50.0
REFLEX_THETA_VEL = 0.05
REFLEX_V_THRESH = 1e-2
REFLEX_TAU_KIN_SAT = 100
REFLEX_PSI_CLIP = 0.999999
REFLEX_EPS_DEAD_MOTOR = 0.04

# =============================================================================
# 25. SATIETY & LOCKOUTS (v30 §2.1.12)
# =============================================================================

TAU_SATIETY = 30
TAU_FAIL = 20
TAU_FAIL_MAX = 200
TAU_NAV_REFRACTORY = 5
N_MOTOR_FAIL_MAX = 3

# =============================================================================
# 26. EDGE TYPE CLASSIFICATION
# =============================================================================
# §2.8 and §4.14. These frozensets are used by:
#   - binder.py: enforcement of self-loop permission (§3.4)
#   - builder.py: emission restriction (§4.14)
#   - concept_graph.py: per-type edge dispatch (§1.12)

# All edge types (§2.8). Imported from the EdgeType enum at runtime; the
# set of names is duplicated here so parameter imports don't require the
# enum module and so that freezes remain stable if the enum is extended.
EDGE_TYPE_NAMES = frozenset(
    {
        "CO_ACTIVATION",
        "TRANSITION",
        "CO_MOTION",
        "CONTRAST",
        "PERIODICITY",
        "PERSISTENCE",
        "TOPOLOGY",
        "DEGREE",
        "CONTACT",
        "SEQUENCE",
        "SYNCHRONY",
        "ORIENTATION_CONTINUITY",
        "SURFACE_GROUPING",
        "ORIENTATION_SEGMENT",
        "CURVATURE",
        "OCCLUSION",
        # [PHASE B] B.11: the six higher-tier edge types (values 21–26).
        "CONTOUR_CONTINUITY",
        "JUNCTION_CONTOUR",
        "CURVE_CONTAINMENT",
        "PART_CONTAINMENT",
        "REGION_CONTENT",
        "CONTOUR_ORIENTATION",
        "JUNCTION_ORIENTATION",
        # [Pass 12] Relational edge types E1–E11
        "CO_LOCATED",
        "ORIENTATION_BEND",
        "ORIENTATION_JUNCTION",
        "AMODAL_LINK",
        "COCIRCULAR",
        "PARALLEL",
        "SYMMETRY",
        "BORDER_OWNERSHIP_EDGE",
        "CURVATURE_SIGN_CONTINUITY",
        "SHARED_BOUNDARY",
    # [Pass 23]
    "CONCENTRICITY",
    "TEXTURE_BOUNDARY_EDGE",
    "SURFACE_FOLD",
    "RADIALITY",
    "SPIRALITY",
    "COLOR_OPPONENT_BORDER",
    "MOTION_OPPOSITION",
    "CROSS_SCALE_IDENTITY",
    "BINOCULAR_DISPARITY",
    "LINE_TERMINATION",
    # [STAGE 6]
    "BOUNDARY_ATTACHMENT",
    "BOUNDARY_SUCCESSOR",
    "ILLUSORY_INDUCER",

    }
)

# §3.4: only these types may have parent == child (none under v31 without self-binders).
SELF_BINDER_TYPE_NAMES = frozenset()

# §4.14: candidates whose edge set is entirely composed of edges from this
# set are scaffolds, not crystallization-eligible.
NON_FAMILY_FORMING_EDGE_TYPES = frozenset(
    {
        "CO_ACTIVATION",
        "TRANSITION",
        "CONTRAST",
        "PERIODICITY",
        "PERSISTENCE",
        "SYNCHRONY",
    }
)

# §4.14: order-1 edge types eligible for family resolution.
FAMILY_FORMING_EDGE_TYPES = frozenset(
    {
        "CONTACT",
        "SEQUENCE",
        "TOPOLOGY",
        "DEGREE",
        "CO_MOTION",
        # [PHASE B] B.11: all six higher-tier types family-form. They are
        # structural containment, so a candidate carrying only these still
        # describes a real arrangement rather than scaffolding. They are
        # deliberately NOT added to NON_FAMILY_FORMING_EDGE_TYPES.
        "CONTOUR_CONTINUITY",
        "JUNCTION_CONTOUR",
        "CURVE_CONTAINMENT",
        "PART_CONTAINMENT",
        "REGION_CONTENT",
        "CONTOUR_ORIENTATION",
        "JUNCTION_ORIENTATION",
        # [Pass 12] Relational edge types E1–E11
        "ORIENTATION_CONTINUITY",
        "SURFACE_GROUPING",
        "CURVATURE",
        "OCCLUSION",
        "CO_LOCATED",
        "ORIENTATION_BEND",
        "ORIENTATION_JUNCTION",
        "AMODAL_LINK",
        "COCIRCULAR",
        "PARALLEL",
        "SYMMETRY",
        "BORDER_OWNERSHIP_EDGE",
        "CURVATURE_SIGN_CONTINUITY",
        "SHARED_BOUNDARY",
    # [Pass 23]
    "CONCENTRICITY",
    "TEXTURE_BOUNDARY_EDGE",
    "SURFACE_FOLD",
    "RADIALITY",
    "SPIRALITY",
    "COLOR_OPPONENT_BORDER",
    "MOTION_OPPOSITION",
    "CROSS_SCALE_IDENTITY",
    "BINOCULAR_DISPARITY",
    "LINE_TERMINATION",
    # [STAGE 6]
    "BOUNDARY_ATTACHMENT",
    "BOUNDARY_SUCCESSOR",
    "ILLUSORY_INDUCER",

    }
)

# §2.3: order-2 binder edge types. The structural-similarity comparison was
# moved out of the Binder into structural_similarity.py (a pure operator that
# emits no edges), so there are NO order-2 edge types in v31. The set is kept
# as the single extension point for a future order-2 binder.

# §3.3: layer computation uses edge types, not member layers.
# edge type exists; the duplication with ORDER_2_EDGE_TYPES is intentional so
# that the layer computation and the emission restriction can be tuned
# independently if the architecture diverges.
EDGE_TYPES_WITH_LAYER_1 = frozenset()

# =============================================================================
# 27. LEGACY (v30 constants retained for backward compatibility)
# =============================================================================
# These constants are used by v30 code paths that have not yet been
# migrated. They will be deleted once v31 migration is complete.
# Values are the v30 §2.1 canonical defaults.

BFS_MAX = 10          # v30 §2.1.7 BFS_max
D_MAX = 10
C_PLAN_MAX = 100      # v30 §2.1.12 C_planMax
TAU_PLAN_MAX = 200    # v30 §2.1.12 τ_planMax
STUCK_PLAN_STEPS = 100
K_PLAN = 20
B_MAX = 3
N_SLOT_CAND_MAX = 5
LAMBDA_DIST = 0.15
PI_ABANDON_BASELINE = 0.5
PI_ABANDON_MIN = 0.1
PI_ABANDON_MAX = 1.0

# =============================================================================
# 28. 3D SENSORY ADAPTER (13_Update §3–§4) — CANONICAL VALUES
# =============================================================================
# Layer-0 preprocessor constants. These are the 13_Update specification
# values; they are scale-appropriate for metric workspaces and MUST NOT be
# re-tuned per environment (the earlier drift — R_CLUSTER 0.12, θ_depth
# 0.035/0.018, R_MIN_SEP 0.05, τ_persist 30, grid 128×96 — was tabletop
# hyper-tuning and has been reverted to spec).

ADAPTER_M_KEYPOINTS = 100        # §3.2 M ≤ 100 sparse corner keypoints
ADAPTER_R_CLUSTER = 0.20         # §3.2 R_cluster (m) common-fate co-locality
ADAPTER_EPS_VEL = 0.03           # §3.2 ε_vel (m/s) common-fate velocity coherence
ADAPTER_V_THRESH = 0.02          # §3.2 v_thresh (m/s) kinematic instantiation
ADAPTER_MIN_CLUSTER_SIZE = 4     # §3.2 |K_u| ≥ 4 keypoints
ADAPTER_R_MIN = 0.04             # §3.2 r_min (m) minimum bounding radius
ADAPTER_R_MAX_OBJ = 0.50         # §4.3 R_max_obj (m) normalization reference
ADAPTER_THETA_DEPTH_HIGH = 0.25  # §3.3 Schmitt upper threshold (m), room-scale default
ADAPTER_THETA_DEPTH_LOW = 0.12   # §3.3 Schmitt lower threshold (m), room-scale default
# ARCHITECT RULING (Item 2): θ_depth is a PHYSICAL UNIT CALIBRATION of the
# depth-discontinuity detector, not a cognitive constant — it must match the
# scene's metric scale. A 6 cm cube cannot produce a 25 cm depth step, so the
# tabletop deployment declares its own calibration through AdapterConfig.
THETA_DEPTH_HIGH_3D_TABLETOP = 0.035  # m — tabletop-scale upper threshold
THETA_DEPTH_LOW_3D_TABLETOP = 0.018   # m — tabletop-scale lower threshold
ADAPTER_R_MIN_SEP = 0.25         # §3.3 R_min_sep (m) 3D NMS merge separation
ADAPTER_EPS_GATE = 0.15          # §3.4 ε_gate (m) predictive centroid gating
ADAPTER_TAU_PERSIST = 10         # §3.4 τ_persist (frames) occlusion memory
ADAPTER_ALPHA_P = 0.20           # §6.1 α_p position low-pass coefficient
ADAPTER_BETA_T = 0.90            # §4.3 Ch3 β_T temporal-coherence EMA
ADAPTER_DEPTH_GRID_W = 64        # §3.3 decimated depth grid width
ADAPTER_DEPTH_GRID_H = 48        # §3.3 decimated depth grid height
ADAPTER_CYCLE_THRESH_PX = 1.0    # §3.2 bidirectional LK cycle-consistency (px)
ADAPTER_ANCHOR_PRIOR_MARGIN = 0.02  # margin on anchor bounding sphere (m)
ADAPTER_RGB_WINDOW_RADIUS = 2    # per-anchor mean-RGB window radius (px), v31 Color lens

# Optical-flow / corner-detector algorithm internals (implementation tuning;
# not constitutional, but centralized here per the single-source rule).
ADAPTER_LK_WIN = 21
ADAPTER_LK_LEVELS = 3
ADAPTER_LK_MAX_ITER = 30
ADAPTER_LK_EPS = 0.01
ADAPTER_ST_QUALITY = 0.01
ADAPTER_ST_MIN_DIST = 7
ADAPTER_ST_BLOCK = 3

# [PHASE F] The Size lens is PURGED: on a uniform patch grid every region
# has identical radial extent, so the lens emitted one constant bin per
# patch (a tautology) and polluted the Part signature. The lens body is
# retained in lenses.py but run_all only calls it when this flag is set.
SIZE_LENS_ENABLED: bool = False
# Size-lens normalization constants were only consumed by the purged lens;
# retained for reference (adapter radii remain the single definition).
# SIZE_RADIUS_MIN = ADAPTER_R_MIN
# SIZE_RADIUS_MAX = ADAPTER_R_MAX_OBJ

# =============================================================================
# 28.1 RECOGNITION / CATEGORIZATION (v30 §2.1.21, §2.31)
# =============================================================================
# Consumed by derived_lenses (recognition homeostasis) and concept_graph
# (disablement cooldowns). Values are the v30 canonical defaults.

THETA_CATEGORIZE = 0.7        # θ_categorize(t) initial categorization threshold
K_CATEGORIZE = 5              # K_categorize max recognition matches per step
KAPPA_CAT = 0.05              # κ_cat categorization homeostasis gain
RHO_CAT_TARGET = 0.2          # ρ_cat* target categorization rate
THETA_CATEGORIZE_MIN = 0.5
THETA_CATEGORIZE_MAX = 0.95
DELTA_THETA_CAT_MAX = 0.05    # Δθ_cat^max max threshold step
TAU_PROGRESS = 500            # τ_progress recognition progress failure window
RHO_PROGRESS_MIN = 0.1        # ρ_progress^min normalized fertility for progress
TAU_REVERT = 3                # τ_revert recognition failure streak threshold
DELTA_CAT = 0.02              # δ_cat recognition hysteresis margin

# =============================================================================
# 28.2 CONSOLIDATOR DISCRIMINATIVE MODE (v31 §5.3.2)
# =============================================================================

_OLD_THETA_SIM_CONSENSUS = 0.8
THETA_SIM_CONSENSUS = max(0.1, _OLD_THETA_SIM_CONSENSUS - _MATCHER_SCORE_DROP)     # consensus-signature graded similarity threshold

# =============================================================================
# 29. MISCELLANEOUS STRUCTURAL BOUNDS
# =============================================================================

TAU_RECOMPUTE_CADENCE = 100      # §4.7 τ recomputation cadence (steps)
TAU_ACTIVE_DRIFT_FRACTION = 0.2  # §4.7 active-set symmetric-diff drift trigger
STATE_PATTERN_INDEX_CAPACITY = MAX_EXPANSIONS  # pipeline_support StatePatternIndex;
                                 # derived: any state the Executor could expand
                                 # to (bounded by max_expansions) stays retained.
NODE_DETECTION_SWEEP_PERIOD = PATTERN_NODE_TTL * 10  # Builder node→detection map sweep
NODE_DETECTION_BLOAT_FACTOR = 2  # sweep triggers above factor × live node count
DIAG_INTERVAL = 25               # v30 §4.7 diagnostic sampling default (steps)
EBAF_TEST_MODE = False           # v30 §2.32.8 test-only credit injection hook
EBAF_T_INJECT = 1000             # injection step when EBAF_TEST_MODE is enabled
GAP_QUEUE_MAX = 100              # Mapper bounded GapSignal queue
CATEGORY_WINDOW_MAX = 10         # Trigger 2A: max positive (and negative)
                                 # situation windows fed to discriminative_core
                                 # per consolidation attempt (bounded compute;
                                 # windows arrive in temporal order)
LABEL_HISTORY_MAXLEN = 10        # Mapper per-label window history bound

# =============================================================================
# 27. BATCH D / P1-1 — ENDOGENOUS CADENCE BOUNDS
# =============================================================================
# Revision OR-bounds. graph_revision() = topology_revision + node_revision
# (ConceptGraph). Waiting-class cadences fire on steps OR graph churn;
# work-class cadences (basin recompute) are pure-revision (HIGH-03).

W_STALL_REVISION = 20
K_MAIN_REVISION = 500
TAU_EXCURSION_REVISION = 100
TAU_EPISTEMIC_REVISION = 50
K_PRUNE_FRONTIER_REVISION = 30
K_FERTILE_REVISION = 100
TAU_PROTO_DECAY_REVISION = 1000

# P1-3 credit propagation to preconditions
D_C = 0.7
MAX_HOPS_CREDIT = 3
# P1-4 partial-failure attribution
GAMMA_BLAME = 0.7
# P1-5 goal-abandon revival (graph revisions before a suppressed goal is
# reconsidered)
N_REVIVE_MIN = 5

# =============================================================================
# [V9 Track 2 — B.15] New constants for the v9 modules
#
# Applied as a DIFF, not as a block splice. Of the draft's 95 names:
#   4 collided with LIVE constants and are OMITTED here:
#       ORIENTATION_N_THETA              draft 12 vs live 24  (hash-changing:
#                                        binder.py:1007/2003/2175/2427 bin by it)
#       ORIENTATION_N_ELONG              draft  8 vs live  5  (hash-changing:
#                                        lenses.py:1297-1299 bin by it)
#       ORIENTATION_ANGLE_RELATION_KAPPA draft 2.0 vs live 1.0 (binder tau_gap)
#       ORIENTATION_ANGLE_RELATION_SIGMA_THETA
#                                        draft 0.15 vs live pi/12 (bend/junction
#                                        angular tolerance)
#     The draft's B.15 was written against a v9 Gabor bank that does not exist
#     in this tree. The v9 Gabor path uses GABOR_N_THETA below (12) and must
#     never shadow a live name; a helper needing a different theta count gets a
#     distinct name.
#   1 was dropped by ruling: MCS_SPECIFICITY_SCALE — B.13 forbids the
#     coverage x specificity form in the same document, and the constant's only
#     consumer was that form (tried in 619e16c, reverted in 6b18560).
#
# NAMING ADJACENCY — read before touching either constant:
#   JUNCTION_MAX_GAP (3.0) / JUNCTION_T_PERP_TOL (0.15) below are the v9
#   parameters for primitives.detect_junctions (the 5-tuple T/Y/X classifier,
#   B.1). They are NOT the tree's v9-era T-junction detection pair —
#   T_JUNCTION_MAX_GAP (6.0) / T_JUNCTION_MAX_PERP_DEV (0.5, parameters.py:312)
#   — which are read by sensory_floor._detect_t_junctions (the 4-tuple
#   detector used by binder._run_occlusion). Two functions, two schemas, two
#   thresholds. Fixing "the" junction constant without checking which detector
#   reads it is the ABSORPTION_MIN_MIN_SIM trap (B.27) again.
#
# Fingerprint expectation for this commit: EMPTY (constants only; nothing
# reads them yet).
#
# Section order follows the draft: V1 Gabor / pyramid, normalization, color,
# orientation, V2 binders, V4, IT, settle, matcher, core.
# =============================================================================

GABOR_N_THETA = 12
GABOR_N_SF = 5
ORIENTATION_RICH_MARGINAL_BINS: int = 60
MAX_M_PREV_SIZE: int = 50_000
GABOR_SF_MIN = 0.06
GABOR_SF_MAX = 0.35
GABOR_SIGMA_X_FRAC = 0.56
GABOR_ASPECT = 0.5
GABOR_KERNEL_MAX = 113

# [FIX 1 / Item round 3] Gabor kernel size from max(sigma_x, sigma_y).
# GABOR_ASPECT = 0.5 makes sigma_y = sigma_x / 0.5 = 2 * sigma_x, so the
# envelope is twice as long along the bar. The old size was based on
# 3 * sigma_x, clipping at 1.5 * sigma_y instead of 3 * sigma_y. The flag uses
# max(sigma_x, sigma_y) = sigma_y so no scale is clipped short along the bar.
# [ROUND 10 / B] Now ON by default: the truncation at ~1.55 sigma along the bar
# was a source of the diagonal/cardinal gain anisotropy; the build phase does
# not need the dark flag. Still env/toggle-overridable for A/B. The cap (113)
# was raised so the coarsest scale (sy ~ 18.7) reaches 3*sy without clipping.
GABOR_KERNEL_SIZE_FROM_MAX_SIGMA: bool = (
    os.environ.get("GABOR_KERNEL_SIZE_FROM_MAX_SIGMA", "1") == "1"
)

# --- [ROUND 10 / PSYCHOPHYSICS] measured V1 population width ---------------
# The graded width of the orientation population (core.population.PopAxis
# sigma_bins) and the width the assembly MDL charges against are NOT tuned by
# hand: they are MEASURED from the bank's OWN orientation tuning.
# diagnostics/_psychophysics.py renders a grating at each band's wavelength,
# reads the per-band orientation curve at the frame centre, and converts the
# interpolated half-width at half-maximum (10.0 deg) to a Gaussian sigma in
# bins (one channel = one bin, step 180/12 = 15 deg):
#     sigma = (HWHM_deg / step_deg) / sqrt(2 ln 2) = 0.6667 / 1.17741 = 0.56621.
# tests/perception/test_psychophysics.py re-measures it and asserts these
# parameters equal the measurement, so a Gabor-kernel or bank edit cannot
# silently change the representation's own resolution -- it fails the contract
# until the number is re-derived and logged (the same discipline the field
# constants use). Previously this width was declared flat at 1.0 bin.
POP_ORIENTATION_SIGMA_BINS: float = 0.566214533525346
# MDL graded-parameter width, in bins: the representation's own finest
# resolution (memory.assembly.parameter_precision_cost_bits charges
# log2(range / width)). Applied per graded internal relation by
# memory.assembly_readout._relation_parameter_widths.
RELATION_PARAMETER_WIDTH_BINS: float = POP_ORIENTATION_SIGMA_BINS

# --- [B.1] Rich complex-cell signature (ORIENTATION_RICH_{nt}_{nsf}) --------
# [B.1] SIFT-style histogram clamp threshold
B1_HIST_CLAMP = 0.2
# [B.1] Minimum phase resultant length for phase-difference computation.
# Below this, the phase is noise-dominated and differences are meaningless.
B1_PHASE_R_MIN = 0.1
# [B1 FIX — AUDIT #1] Front-end uses DIVISIVE normalization, NOT theta-smoothing.
# theta smoothing with sigma=pi/4 collapses 12 orientations to ~3 channels.
# RF_FRAC: pooling covariance = RF envelope covariance * RF_FRAC**2.
#   0.3 => pool over ~30% of the RF (position tolerance without merging
#   two distinct nearby features).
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
# [STAGE 6 / 0b] PER-CHANNEL BORDER DISCARD (perception/contour_field.py).
# The peak extraction discards every peak within k // 2 px of the frame, k being
# the LARGEST kernel of the bank: 56 px on each side of a 256 px image, for
# every channel, although the finer channels' own kernels need 37 / 24 / 15 /
# 10 px.  ON: the frame is cut into nested zones of border distance and in each
# zone the peaks come from the channels whose own kernel fits there (never
# closer than the 16 px extraction floor).
# OFF (default): the single margin, byte for byte.
# Measured (diagnostics/results/phase6_border_clearance.txt and
# phase6_closure_per_channel.txt); see diagnostics/REPORT.md, Stage 6, 0b.
FIELD_BORDER_DISCARD_PER_CHANNEL = False
# [STAGE 6 / R3, direction 1] THE BINDER'S POSITION MAP.
# `Pipeline.step` hands the binder a COPY of the anchor-position map made
# before the higher lens tier runs.  The tier then registers positions for its
# own anchors (peaks, chains, corners, EndStopped, RegionShape, ...) in the
# lens tier's map only, so every binder writer that asks for such an anchor
# gets nothing and skips: 0 of 4,106 EndStopped and 0 of 1,050 RegionShape
# detections had a position in the binder (diagnostics/results/
# phase6_position_map.txt).  ON: the binder's map is completed from the lens
# tier's before each level is emitted, and `_run_part_containment` (which
# lived in a level no caller ever asked for) runs with the v4 level.
# OFF: the stale copy, byte for byte.
BINDER_COMPLETE_POSITION_MAP = True
# [STAGE 6 / R1, R2, R3, R5] THE MEASURED RELATIONS (one grouped switch).
#   R1  BOUNDARY_ATTACHMENT: a local feature's place on an extended boundary
#       (perception/attachment.py), written only when the host is unambiguous
#   R2  PEAK_CHAIN -> CONTOUR_PEAK as the known-host case of R1, and
#       BOUNDARY_SUCCESSOR between consecutive member peaks
#   R3  EndStopped and RegionShape through R1; ILLUSORY_INDUCER
#   R5  the CurveComplex link rule: one step of geometry between contour
#       ends, each end linked at most once (lenses/v4.py)
# OFF: none of these is written and the CurveComplex lens is the old one.
GRAPH_STAGE6_RELATIONS = False
# [M60-C / C3] THE ORDER-ALONG-CHAIN EDGE, on its own switch.
#
# `GRAPH_STAGE6_RELATIONS` above groups five relations that read as one bundle
# but are not one: BOUNDARY_ATTACHMENT, ILLUSORY_INDUCER and R5's CurveComplex
# link rule each also change what the CurveComplex lens GROUPS ON, while R2's
# BOUNDARY_SUCCESSOR changes nothing but which EDGES exist. C3 needs only the
# edges, so it gets its own switch and the grouped flag keeps its old meaning
# (this flag is read as `grouped OR successor`, so turning the group on still
# turns this on -- the change is additive only).
#
# WHAT IT ADDS, measured: EDGE_BOUNDARY_SUCCESSOR, one edge per consecutive pair
# of PEAK_CHAIN member peaks, carrying arc_gap (wavelengths) and turn (radians).
# It abstains when a member position is unresolved and merges pairs that are the
# same node. ON because the census showed the edge type emitted ZERO times on
# every view -- a written, tested relation that no view could ever contain.
GRAPH_CONTOUR_SUCCESSOR = True

# [M60-C / C3] HOW MANY LOCAL LANDMARKS EACH CONTOUR LANDMARK RELATES TO.
#
# The curvature-sign relation used to walk EVERY pair within 2R: a proximity
# graph, quadratic in the view, whose bearing was not measured against any frame
# so the same arrangement scored differently after the object turned. C3 replaces
# that with the k NEAREST landmarks, so the relation is local and the bearing is
# taken in the source's own tangent frame. 0 disables the placement arm.
CONTOUR_LANDMARK_KNN_K = 4

#: [M61 / STEP 4a] THE MATERIAL-BOUNDARY CLIQUE.  TEXTURE_BOUNDARY and BORDER_OWNERSHIP are
#: emitted ALL-PAIRS: every material region is compared with every other within 2.5 * r_scale,
#: which at 32 DEV objects produced 698648 edges, 56.1% of the whole edge term in those two kinds
#: alone (243037 + 148670).  That mass is what every other measurement in this mission has been
#: diluted by.
#:
#: The limit REUSES the tree's own pattern (`orchestration/binder.py`, the contour-landmark
#: k-NN block: `CONTOUR_LANDMARK_KNN_K`, nearest neighbours by distance, computed once per
#: source), and adds the MATERIAL DIVERGENCE FLOOR below.  Nothing is dropped: a kind keeps its
#: job and its emission, it is simply measured against its LOCAL neighbours instead of all of
#: them.
#:
#: SYMMETRY (A1).  The kept set must be the UNION OF BOTH DIRECTIONS, not a row-wise top-k.  A
#: row-wise top-k makes the edge set asymmetric -- i is kept as j's neighbour but not the
#: reverse -- so the same pair reads differently depending on which side is scored first, which is
#: the defect the retired M21 `score_bags` trap had in another form.  The union is computed by
#: keeping an edge if EITHER endpoint names the other in its own k nearest.
MATERIAL_CLIQUE_KNN_K: int = int(os.environ.get("MATERIAL_CLIQUE_KNN_K", "6"))
#: [M61 / STEP 4a] the MATERIAL DIVERGENCE FLOOR: a boundary between two regions that measure the
#: SAME material is not a boundary.  The emitter already computes the mean divergence
#: (`mat`, 0..1); this floor requires it to be at least this before an edge is emitted at all.
#: 0.0 is OFF (every pair survives), so the flag ships inert.
MATERIAL_DIVERGENCE_FLOOR: float = float(os.environ.get("MATERIAL_DIVERGENCE_FLOOR", "0.0"))
# [STAGE 6 / R1, pre-registration Amendment 3.1] A feature the data structure
# names as a member of SEVERAL hosts of one kind (an Orientation cell where
# the cell graph branches is listed by every Contour that ends on it) is
# attached to each of them: recorded memberships are facts, not rival guesses.
# False: the Amendment-2 treatment (tangent agreement picks one, or nothing).
# Read only under GRAPH_STAGE6_RELATIONS.  It exists so that R6 can report
# what the gate owes to this rule, which was written after presence counts
# had been seen.
ATTACHMENT_EVERY_NAMED_HOST = True
# [STAGE 6 / TRACK M] THE RELATION WALKER (matching/relation_walker.py): a
# correspondence grown along measured relations from a few seeds; signature
# similarity is only a gate; attributes are attached afterwards; the score is
# a Jaccard on preserved relations and a pair of graphs below the minimum
# support has NO score.  ONE switch, read at ONE place
# (`matching.relation_walker.match_evidence`).  OFF (default): that function
# is `memory.cores.evidence_score`, the old matcher, untouched.
MATCH_RELATION_WALKER = False
# [O5] Thread count for the value-preserving field/V1 loops. This is a
# PERFORMANCE knob only: every task writes a disjoint output slice, so the
# produced arrays are byte-identical at any value (proven in the O5 harness
# and tests/perception/test_field_threads_and_cache.py). It is still folded
# into field_fingerprint() so a change cannot silently reuse a cache entry
# whose producing configuration differs.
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
#: [M57 / 3.4] IS THE DIVISOR ORIENTATION-SELECTIVE?  ON (the fix) the pool is the cross-
#: orientation sum plus the co-axial sum, mixed at DIVISIVE_W_CROSS / DIVISIVE_W_SPATIAL and
#: weighted by the two widths above; OFF (the shipped-before behaviour) it is the flat sum over
#: every (theta, sf) channel.  A measurement switch: both arms run the same code, and the flag
#: keys the field cache (perception/contour_field.field_fingerprint).
FIELD_DIVISIVE_THETA_SELECTIVE: bool = True
DIVISIVE_SIGMA_SF = 0.8             # log2 spatial-frequency width
DIVISIVE_ANISO_POOL_RADIUS = 16.0   # px; NOT DIVISIVE_POOL_RADIUS
                                    # (2.0, live, and bound as
                                    # normalize_2d's isotropic default)
COLOR_CONTRAST_RADIUS = 3
ILLUMINANT_TOP_FRAC = 0.1

#: [M48 / PART A(b), SHIPPED ON] `PLACEMENT_ILLUMINANT_LINEAR` -- A DECLARED BUG FIX.
#: ON: the "white" mask is chosen by BT.709 luma on LINEAR light.  OFF: BT.601 luma on the
#: sRGB-ENCODED values, which is what the tree shipped and is wrong twice over.
#: Movement with it on: five pins -0.0008..+0.0009 (ordering kept), 13 audit cells -0.0004
#: margin, AUC 1.000 either way.  Reported as noise on a verified fix, so it ships ON.
#:

#: [M48 / STEP 3] THE POOLED SIGNATURE MAY CREATE CANDIDATES.  Off: the matcher's candidate set is
#: exactly the kernel's non-zero cells, as it has always been.  On: a zero cell whose two places
#: agree in their gated pooled reading (perception/pooling.py, PLACE_POOL) is opened at
#: `ALPHA * smallest kernel value in the row`, so it is admissible to the alignment but can never
#: outrank a kernel cell -- admission, never credit.
PLACEMENT_POOL_SEED = False

#: The chance-corrected population overlap a zero cell must clear before the seed opens it.
PLACEMENT_POOL_SEED_FLOOR = 0.60

#: The seeded cell opens at this fraction of its row's smallest positive kernel similarity.
PLACEMENT_POOL_SEED_ALPHA = 0.05

#: How many agreeing places a node may open.  One is the thinnest slice: exactly one candidate
#: per node, so the seed can admit a place the kernel masked without flooding the cap.
PLACEMENT_POOL_SEED_TOP = 1

#: The seed's floor is relative: a cell must agree better than this percentile of the pair's own
#: place-by-place overlap (with PLACEMENT_POOL_SEED_FLOOR as an absolute backstop).
PLACEMENT_POOL_SEED_Q = 99.0

#: [M54 / ITEM-2] Null-referenced evidence gate for seed_cells: a cell is opened only when its
#: chance-corrected overlap exceeds the pair's own null median by Z * max(1.4826 * MAD, 0.05)
#: AND clears the absolute backstop PLACEMENT_POOL_SEED_FLOOR. Replaces the rank quota.
PLACEMENT_POOL_SEED_Z = 3.0

#: [M51 / STEP 2] THE COMBINED PLACE SIGNATURE (PLACE_SIG).  On: a place's pooled reading is
#: combined by MAX over its scales instead of the mean, so the sharpest reading survives (M47
#: measured the mean at 0.771 against the dense field's 0.887).  It reaches the matcher through
#: the seed, which reads the same stored population.
PLACEMENT_POOL_COMBINED = False

#: Which merge the combined signature uses across scales (max = elementwise max + renormalise).
PLACEMENT_POOL_MAXPOOL = True

#: [M52 / STEP 2] THE REAL COMBINED PLACE SIGNATURE (PLACE_SIG, 33 axes).
#: Combines 5 components per place: (a) max-pooled interior-gated dense content, (b) surround-Weber
#: + absolute-level context, (c) owning/nearest SURFACE_PATCH material, (d) CURVE_COMPLEX membership,
#: (e) JUNCTION/relation population.  Unmeasured components abstain (flat uniform population).
PLACEMENT_PLACE_SIG = False
PLACEMENT_PLACE_SIG_GATED = True
PLACEMENT_PLACE_SIG_MAXPOOL = True
PLACEMENT_PLACE_SIG_SURFACE = True
PLACEMENT_PLACE_SIG_CURVE = True
PLACEMENT_PLACE_SIG_RELATIONS = True
#: [M52 / C3] Membership rung for (d) CURVE_COMPLEX and (e) JUNCTION: when True, uses graph-edge
#: membership (abstaining when a place belongs to no complex/junction) instead of nearest-neighbour.
PLACEMENT_PLACE_SIG_MEMBERSHIP = False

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

#: [M57 / B3.1] REPRODUCTION-ONLY.  The chromatic planes handed to the oriented bank are the
#: ones `perception.filters.opponent_channels` returns, which are already on the encoded image's
#: own scale (`r - g`, `b - 0.5(r + g)` for pixels in [0, 1], i.e. in [-1, 1]).  The historical
#: line divided them by 255 a SECOND time, which put every chromatic Gabor response 255x below the
#: luminance response it is maxed against -- median rg/lum energy 1.69e-3 and a chromatic win share
#: of 1.1e-5, so the bank was dead (Topology/m57_b31_chroma_scale.json).  The division is gone.
#: With this ON the old division is restored, for reproducing the historical number only.
#: [M57 / ITEM 1] RENAMED so it reads as what it is: a reproduction switch, not a tuning knob.
#: Every live path reads `LEGACY_REPRO_CHROMATIC_BANK_DIV255`, which is False on the shipped tree;
#: the old name is kept as an alias ONLY so a stored harness that sets it still moves the same
#: quantity, and the alias is resolved at read time (see `perception.observation_2d`).
LEGACY_REPRO_CHROMATIC_BANK_DIV255: bool = False
#: @deprecated: the pre-rename spelling of `LEGACY_REPRO_CHROMATIC_BANK_DIV255`.  Reproduction only.
CHROMATIC_BANK_RESCALE: bool = False

#: [M63 / D18 / ARM A] LINEARIZE OPPONENT PLANES BEFORE THE CHROMATIC GABOR BANK.
#:
#: The luminance plane fed to `compute_responses` is BT.709 on LINEAR light (see the
#: `linear_grey` call in `opponent_channels`), but the opponent planes are `r - g` and
#: `b - 0.5(r + g)` on the ENCODED image -- two different scales, so the chromatic bank
#: answers a different quadrature question than the luminance bank it is maxed against.
#: When ON, the chromatic planes are linearized (gamma-decoded) before the Gabor
#: convolutions, so the chromatic bank answers the SAME linear-light luminance-quadrature
#: question and the elementwise-max combine is on comparable terms. Default OFF: bit-identical
#: to the shipped behaviour until this representation arm is measured.
CHROMATIC_OPPONENT_LINEARIZED: bool = False

#: [M64 / PHASE 2.2] FEED THE CHROMATIC GABOR BANK THE COLOR-CONSTANCY-CORRECTED
#: OPPONENT PLANES.
#:
#: The chromatic planes handed to the oriented Gabor bank (`_rg_plane` / `_by_plane`,
#: `perception/observation_2d.py`) are read from the RAW `opponent = opponent_channels(
#: raw_image)`, even though `color_constancy` already produces a `corrected_rgb` and a
#: `corrected_opp = opponent_channels(corrected_rgb)` on the very next line.  The corrected
#: opponent is computed but only consumed by `color_contrast` (the retinex/contrast path),
#: never by the chromatic Gabor bank that drives isoluminant contour and colour-boundary
#: nodes.  So the chromatic bank answers a quadrature question on the illuminant-contaminated
#: encoded opponent, while the luminance bank it is maxed against is on adapted light.
#:
#: When ON, the non-linearized chromatic planes read `corrected_opp[..., 1]` / `corrected_opp
#: [..., 2]` instead of the raw `opponent`, so the chromatic bank runs on the same
#: illuminant-corrected domain as the luminance bank.  Default OFF: bit-identical to the
#: shipped tree (the raw planes are used exactly as before).
CHROMATIC_OPPONENT_COLOR_CONSTANCY: bool = False

#: [M63 / D18 / ARM B] KEEP THE LUMINANCE-ONLY SIMPLE SEPARATE FROM THE COMBINED SIMPLE.
#:
#: `simple` is max-combined with the chromatic simple responses so the contour tracer sees
#: isoluminant boundaries -- right for the TRACER, but it means a chromatic region has no
#: clean luminance ON/OFF phase anywhere.  `simple_lum` (the pre-combine copy) is stored and
#: used by PolarityLens to split ON from OFF; when ON, the combined simple is ALSO kept so the
#: tracer's chromatic view and the polarity's luminance view are both available without
#: either being derived from the other. Default OFF: bit-identical (both views already exist,
#: this only records the combined simple for a consumer that wants it directly).
CHROMATIC_COMBINED_SIMPLE_RETAINED: bool = False

#: [M63 / D21 / ARM] SYMMETRIC CHROMATIC WINNER BASELINE.
#:
#: In the chromatic Gabor max-combine, the rg mask `_m_rg` is compared against the
#: ORIGINAL luminance `complex_`, but the by mask `_m_by` is compared against the
#: rg-AUGMENTED `complex_` -- one step ahead.  The two opponent channels therefore do not
#: compete on the same baseline: by is held to a strictly higher bar (it must beat rg too),
#: which asymmetrically suppresses the by-channel and is the off-by-one in the simple mask.
#: When ON, both masks are computed against the SAME original-luminance baseline and the
#: rg-vs-by winner is decided by an explicit magnitude comparison, so both channels compete
#: symmetrically. Default OFF: bit-identical to the shipped sequential combine.
#: [M64 / PHASE 2R.3d] D21 RESOLUTION.  M63-B D3 claimed flipping this ON was
#: "structural" (-519 node delta); M64-A called it the only structural arm
#: (DEFERRED).  The FRESH c0c census (RECIPE ON) shows it BIT-IDENTICAL (0/0
#: delta): the -519 was the F5 stale-cache number, not a real graph change.
#: The ON path IS real code (observation_2d.py ~1163) and runs when the flag is
#: True, but on the census graphs the symmetric-winner arithmetic produces the
#: same complex_/phase/simple as the shipped asymmetric path -- the two opponent
#: channels' winner is decided identically in practice.  RESOLVED: D21 is a
#: documented bit-identical arm, not a structural defect; the -519 claim is
#: retired as a stale-cache artifact.
CHROMATIC_WINNER_SYMMETRIC: bool = False

#: [M57 / B3.3] MEASURE TEXTURE, NOT COLOUR, in the texture-boundary lens.  `TextureBoundaryLens`
#: took its two flank descriptors from the OPPONENT planes (`o0, o1`), i.e. it measured colour
#: contrast across the boundary and called the emission a texture boundary.  With this ON the two
#: flanks are described by the oriented-bank energy at the boundary's own spatial frequency, in the
#: chain's own frame: the slot vector becomes (arc_pos, dtheta, dlogsf, d_orientation_divergence,
#: d_scale_divergence, lum_dist, conc_a, conc_b), where orientation divergence is the axial angular
#: distance between the two flanks' dominant orientations (period pi) and scale divergence is the
#: |log2| ratio of their dominant spatial frequencies -- the two quantities a TEXTURE step is made
#: of (Bergen & Adelson 1988; Landy & Graham 2004).  Default OFF until the measurement clears the
#: registered bar; see Topology/m57_b33_texture_boundary.json.
#: [M58 / PART 2a, F5] `TEXTURE_BOUNDARY_GABOR` emits the two texture divergences (`dtheta`,
#: `dlogsf`).  Two unit defects were FIXED in this mission and both stay fixed in the emitter:
#: `dlogsf` was written as a magnitude into a slot whose table is SIGNED on [-1.5, +1.5] (so the
#: lower half of the span was unreachable and the quantiser pinned one bin), and `dtheta` was
#: written as an axial distance in [0, pi/2] into a slot registered on [0, pi].
#:
#: WITH THE UNITS FIXED THE DIVERGENCE ITSELF IS MEASURED INERT ON THIS CORPUS: on apple1/000-000
#: (33 texture-boundary nodes, 17 flank members) `|dlogsf|` spans 0.000-0.153 octaves against a
#: 0.25-octave agreement floor, so ZERO members clear it and the slot is constant at its zero bin
#: on every node; `dtheta` spans 0.000-0.134 rad against a 6-degree (0.105 rad) floor, so at most
#: one member clears it and the 24-bin slot carries 2-3 values, all in its first bin.
#:
#: WHAT THE FLAG IS WORTH, CORRECTED: I first wrote that switching it off "moves no node class,
#: so it is a free reproduction switch".  That is FALSE and is on the record: with the flag OFF this
#: lens never measures a texture step, so every pair fails the texture role and is re-named a COLOUR
#: boundary -- measured on the same image, 33 TextureBoundary + 69 ColorBoundary with the flag ON
#: become 0 + 161 with it OFF.  The flag does not delete a class; it REASSIGNS 33 nodes out of it.
#:
#: SO IT SHIPS ON.  The unit fixes hold, and switching the class off is a representation change that
#: would be justified by a measurement (PART 4's per-term AUC), not by a parameter default.  ON is
#: the position the record already had; the reason is now the corrected one.
TEXTURE_BOUNDARY_GABOR: bool = True

#: [M54 / ITEM-3c] Dense nodes and DENSE_IN_PLACE / DENSE_PROXIMITY edges in the shipped graph
#: (no score credit / no denominator mass; neutral on 5 pins, +1362 nodes / +10020 edges). Shipped ON.
PLACEMENT_DENSE_FIELD = True
PLACEMENT_DENSE_JOIN = True
#: `perception/filters.illuminant_estimate` builds its "white" mask from
#:     lum = 0.299 R + 0.587 G + 0.114 B
#: on sRGB-ENCODED values: BT.601 luma applied to a non-linear signal.  Two things are wrong with
#: that as a luminance: the coefficients are for a different primaries set than the one the pixels
#: are in, and the encoding is not proportional to light, so the mask selects the wrong pixels (a
#: mid-grey and a mid-light differ by a factor 5 in linear light and by 1.2 in the encoded values).
#:
#: ON: the luminance is BT.709 on LINEARISED values (the same `srgb_to_linear` + `BT709_Y` the
#: tree already uses for its grey), and the mask is taken on that.  This MOVES EVERY CELL, so it
#: ships dark until its movement is measured on the five pinned pairs and the 13 audit cells --
#: the measurement is `Topology/m48_illum.py`, and the numbers are in Topology/M48_REPORT.md.
#: It is in `_FRONTEND_SWITCHES` (eth80_frontend.py), so the graph cache key moves with it.
PLACEMENT_ILLUMINANT_LINEAR: bool = os.environ.get("PLACEMENT_ILLUMINANT_LINEAR", "1") not in ("0", "false", "")

LUM_SALIENCE_MULT = 0.25
CHROMA_SALIENCE_MIN = 0.10
ENERGY_MASK_MIN = 0.15
ORIENTATION_N_SF = 5
ORIENTATION_N_PHASE = 4
ORIENTATION_N_CONTRAST = 16
ORIENTATION_MIN_RESPONSE = 0.02
ORIENTATION_NEIGHBOR_MULT = 3.0
SIMPLE_CELL_GAIN = 0.8
SIMPLE_PHASE_SNR_MIN = 0.4
SIMPLE_SNR_FLOOR = 0.1
# [B.30 Tier-1 Fix A / B.15] |normalized signed phase-0 response|
# above this classifies the anchor as ON- or OFF-dominant; below, as
# balanced. Consumed by polarity_lens.PolarityLens._anchor_polarity.
POLARITY_ON_THRESHOLD = 0.35

#: [M64 / PHASE 2.2] UNIFY THE POLARITY LENS'S RICH PATH WITH THE SUBPIXEL FIELD
#: QUADRATURE.
#:
#: `PolarityLens` reads a polarity for each anchor through TWO paths: the RICH path
#: (`observation.get_gabor_responses(anchor)`, a per-region Gabor summary at the anchor's
#: pixel) and the FIELD path (`_field_quadrature_at`, a bilinear sub-pixel sample of the V1
#: even channel with the ON/OFF halves separated).  The rich path is tried FIRST, so a rich
#: observation never reaches the sub-pixel field reading even when the field is available --
#: the two paths can disagree on a node that slides across a pixel boundary, and the rich path
#: reads one pixel instead of a sub-pixel quadrature.
#:
#: When ON, the field sub-pixel quadrature is preferred for EVERY anchor (rich or not), and
#: `get_gabor_responses` is only the fallback when no field is available.  Default OFF:
#: bit-identical to the shipped tree (the rich path is tried first, exactly as before).
POLARITY_RICH_FIELD_UNIFIED: bool = False

# [B.46] Retinal ON/OFF front end (draft: retinal_frontend.py).
# Difference-of-Gaussians center/surround, then half-wave rectified
# into the ON and OFF channels the Gabor bank runs on separately.
RETINAL_CENTER_SIGMA = 1.0
RETINAL_SURROUND_MULT = 3.0

# [B.47] End-stopped (hypercomplex) cells, draft: end_stopped.py.
ENDSTOP_HALF_LENGTH_PX = 6.0
ENDSTOP_FLANK_K = 0.7
ENDSTOP_N_SAMPLES = 11
ENDSTOP_THRESHOLD = 0.05

# [B.48] Dimension-specific feature attention (Reynolds & Heeger 2009).
ATTENTION_BETA_FEAT = 0.4
TEXTURE_MIN_WINDOW = 8

#: [M57 / 3.10] THE CONTENT WINDOW.  A population is measured on the window the CONTENT at its
#: node measured, not on a fixed box: `content_window_at` reads the local multi-scale energy
#: radius (the distance at which the summed V1 bank energy falls to `CONTENT_WINDOW_ENERGY_FRAC`
#: of its value at the node) and clamps it to
#: `[TEXTURE_MIN_WINDOW, CONTENT_WINDOW_MAX_PX] * front_end_scale`.
CONTENT_WINDOW_ENERGY_FRAC: float = 0.5
CONTENT_WINDOW_MAX_PX: float = 48.0
#: [M57 / 3.10, RETIRED M58 / PART 2c] THE FIXED GRID IS GONE.  This used to be the side of a
#: `CONTENT_NODE_CELLS` x itself lattice: one node per cell, at the cell's energy peak.  The gates
#: were real repairs and they are kept, but the GRID was not a property of the content -- it put a
#: seed where the partition said to look, capped the count at 36 by construction, and gave a large
#: object one node per cell however much structure it had.  The seeds are now the non-maximum-
#: suppressed local maxima of the energy map (see `content_anchored_points`), which is
#: content-driven in both directions.  Kept only so an old harness that sets it still runs; the
#: value is READ BY NOTHING (grep: no live consumer), which is asserted by
#: `tests/test_m58_no_lattice`.
CONTENT_NODE_CELLS: int = 6
#: [M58 / PART 2c] The two bounds on the content-driven seeds -- both SAFETY, neither structure.
#: `sep` keeps two seeds from being the same material sampled twice, at the material scale rather
#: than the detector's own 2 px NMS; `cap` bounds a frame's work.
CONTENT_NODE_MIN_SEP_PX: float = 8.0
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
EDGE_N_CONTRAST = 16
EDGE_N_SHARPNESS = 8
EDGE_N_ORIENT = 24
# [P1-5] THE ASSOCIATION FIELD'S ORIENTATION LIMIT, DERIVED FROM THE BANK.
#
# The cocircular fan's rays deviate from the reference axis by
# `half = asin(AF_PERP_FRAC / AF_LONGITUDINAL_MULT)` (perception/
# contour_field.py), and the alternate-segment theorem turns that deviation
# into a predicted orientation `theta_ref + 2*joff`: the fan's ORIENTATION
# EXCURSION is therefore 2*half.
#
# The limit used to be a FREE constant (0.35 rad) that no geometry
# produced, so the fan could be refused for being narrow (the comparison
# was inverted) or allowed for being wide, and the two numbers could
# disagree. The limit is now the BANK'S OWN ORIENTATION RESOLUTION: the
# angular gap between two adjacent Gabor orientation channels. A fan whose
# predicted orientation stays inside that gap names a direction the bank
# can still resolve as local to the reference; beyond the gap it reads a
# channel that is not the reference's neighbourhood at all.
#
# The two numbers now come from ONE geometry -- the excursion is derived
# from the AF constants, the limit is derived from the bank -- so they
# cannot disagree. The admission condition is exactly
#     AF_PERP_FRAC / AF_LONGITUDINAL_MULT <= sin(pi / (2 * GABOR_N_THETA))
# i.e. 0.1 <= 0.1305 for the shipped constants, so the derived fan
# (2*half = 0.2003 rad) is admitted by the derived limit (0.2618 rad).
# Proven by diagnostics/_p0_af_geometry.py (which also shows the field's
# output is byte-identical before and after the change).
#
# PROVENANCE: rule = "the limit is the bank's own orientation channel gap";
# data source = the Gabor bank's own geometry (GABOR_N_THETA; no corpus);
# date = 2026-10-22; mechanism version = association-field-v3 (the field's
# own formula version is contour_field._FIELD_FORMULA_VERSION = 2).
AF_CHANNEL_GAP_RAD = math.pi / GABOR_N_THETA
AF_MAX_DELTA_THETA = AF_CHANNEL_GAP_RAD
AF_PERP_FRAC = 0.3
AF_LONGITUDINAL_MULT = 3.0
AF_SIGMA_THETA = 0.15
# [AF RE-DERIVATION, Round 6] The association field is MODULATORY, not
# additive: integration = driving * (1 + AF_GAIN * facil/(driving+facil)).
# Facilitation can only amplify local (driving) evidence, never create it in a
# channel with no local energy, so a cross segment bridging two structures
# gets no support in the gap. AF_GAIN bounds the maximum amplification
# (1 -> up to 2x) and is a fixed principled value, not a tuned knob.
AF_GAIN = 1.0
# [P1-6] THE CONTOUR_PEAK GRADED SLOTS' SPANS -- MEASURED, NOT TUNED.
#
# The peak's STRENGTH and COHERENCE slots are graded quantities with a
# SPAN (the "clip"): the bin is floor(value / span * 8) and the graded
# population bump is centred on the same continuous position. The spans
# were free constants taken from a STALE measurement (5 images, an older
# field formula): STRENGTH_CLIP = 20 with a claimed p50 of 17.0 (so the
# top bin was a saturated plateau) and COHERENCE_CLIP = 0.15 with a
# claimed max of 0.147 (so the axis barely used its span).
#
# RULE: the span of a graded slot is the measured MAXIMUM of the quantity
# over the real corpus -- the quantity's own range end, which is what
# perception/contour_peak.py has always documented ("bin edges are chosen
# from these observed ranges; anything outside the range is clipped to the
# nearest edge"). Nothing is fabricated and nothing is tuned: a value
# outside the corpus's range (a new frame, a different corpus) is clipped
# to the edge, which is the declared behaviour of a clip.
#
# MEASUREMENT (the data source of the two constants below): 4200 field
# peaks over 16 real ETH-80 frames (8 classes x 2 instances, canon 256,
# the PRODUCTION luminance), measured by
# diagnostics/_p0_peak_distributions.py:
#   integration_strength: min 0.0194, p01 0.391, p10 2.802, p50 3.238,
#                         p90 3.996, p99 22.429, max 29.838
#   coherence:            min 0.0955, p01 0.1075, p10 0.1216, p50 0.1527,
#                         p90 0.2117, p99 0.3030, max 0.4925
# The OLD coherence clip saturated the population: with 0.15, 72 % of the
# measured peaks (p50 = 0.1527) landed in the TOP bin, so the coherence
# slot carried one level for most of the population. The strength
# distribution is strongly bimodal (a bulk at ~3.2 and a thin tail to
# 29.8), so its linear axis stays coarse in the bulk -- that is the
# measurement's shape, not a choice.
#
# PROVENANCE: rule = "the span is the measured maximum over the corpus";
# data source = diagnostics/_p0_peak_distributions.py over 16 real
# ETH-80 frames (4200 peaks); date = 2026-10-22; mechanism version =
# contour-field-v2 (field formula version 2) / contour-peak-v3.
CONTOUR_PEAK_STRENGTH_CLIP = 29.84
CONTOUR_PEAK_COHERENCE_CLIP = 0.4925
# [FIGURE-GROUND CUE WEIGHTS] RETIRED with the entity path. The weight
# vector named the RESERVED region/global keys (`symmetry`, `small_area`,
# `lower_region`, `familiarity`) -- a global shape/region decision the
# emergent-objecthood mandate forbids. The live weights are the FITTED
# log-odds file src/parameters/_ownership_weights.json (convexity,
# enclosure, t_junction), read by perception/fragment_ownership.py.
# [FIGURE-GROUND FUSION] A/B switch for the cue combiner on the per-vertex
# ownership signal. True: combine convexity + enclosure + texture + colour +
# gravity through BO_WEIGHTS (perception/ownership.py). False: the legacy
# four-term weighted sum (curvature/texture/colour/gravity). Structural
# switch only; the cues themselves are unchanged.
# [SIGNED EDGE VOCABULARY] A/B switch for the signed figure-ground edges:
# EDGE_BORDER_OWNERSHIP carries sign=+1 (the entity is the figure side) or
# sign=-1 (the entity is the ground side, i.e. the neighbour owns the border),
# and anti-phase OCCLUSION edges are emitted figure -> ground. False restores
# the prior unconditional sign=+1 on the ownership channel.
BO_SIGNED_EDGE_ENABLED: bool = True
# [INTERIOR FIELD] bounded-diffusion interior/exterior field
# (perception/interior_field.py). A bounded geodesic (min-plus) relaxation on a
# fixed-size working grid; deterministic, O((h+w)*hw). Enclosure is measured as
# the EXTRA path cost edges impose on escaping to the frame, so it fills
# interiors and reads 0 on a blank image. The one stated limit of the scheme:
# a boundary whose edge cost is below INTERIOR_EDGE_PENALTY is not seen as a
# barrier.
INTERIOR_EDGE_PENALTY: float = 6.0
INTERIOR_ENCLOSURE_SCALE: float = 3.0
INTERIOR_WORK_SIZE: int = 64
INTERIOR_PROBE_PX: float = 3.0
INTERIOR_FIELD_CACHE_SIZE: int = 8
# [INTERIOR FIELD -- NOISE GATE] The gradient magnitude is gated by its own
# NOISE FLOOR before it is normalised: only a gradient above the frame's
# median magnitude counts as an edge, so the background's gradient noise
# stops being a barrier. Provenance: the field's own contract is that a
# point whose cheapest escape to the frame crosses no edge must read 0
# (exterior) -- but the raw magnitude, normalised by its 95th percentile,
# puts the background's noise at ~0.3 of the scale, so EVERY escape paid
# extra cost and the field saturated (measured: 87% of a real frame at
# enclosure > 0.99, and 0 of 2137 captured parts had any flank support).
# Re-measured on synthetic corpora (diagnostics/enclosure_sat_probe.py),
# rule written first: "the exterior must reach the frame edge"; blank frame
# reads enclosure ~0 at every percentile, but a textured frame falsely
# encloses 70.8% of its exterior at the median (floor=50) vs 10.1% at floor
# 90, while the blank frame stays at 0 everywhere. The floor is therefore
# the 90th gradient percentile: the gradient magnitude gate must suppress
# background gradient noise so object exteriors are not falsely enclosed.
# mechanism version interior-field-v3, date 2026-10-22.
#
# [O4 RE-DERIVATION, 2026-10-25] The chamfer was made ISOTROPIC (8-neighbour,
# sqrt(2) diagonals; it was Manhattan). Re-running the same rule on the same
# corpora (5 texture seeds + disk/rect/blank) shows the Manhattan bias was
# itself suppressing part of the false enclosure, so the OLD value no longer
# meets its own recorded criterion: at floor 90 a textured frame now falsely
# encloses 22.9-25.0% of its exterior above 0.5 (was ~10%). Floor 95 restores
# the pre-registered ~10% (9.9-11.3% across the 5 seeds) while a compact
# object's interior still reads enclosure > 0.99 over 13.5% of the frame
# (disk r=25: 1963 px = 12.0%; rect 40x40: 1600 px = 9.8%), i.e. essentially
# the whole object, and the blank frame stays 0.0 everywhere. The floor is
# therefore the 95th gradient percentile under the isotropic metric.
# mechanism version interior-field-v4, date 2026-10-25.
INTERIOR_EDGE_FLOOR_PCT: float = 95.0
# interior-field edge map v5 (2026-11): the p95 floor above is retained ONLY for
# the cache fingerprint; the edge map now uses a measured noise floor,
#   floor = median + K * 1.4826 * MAD of |grad|,  scale = SCALE_PCT percentile of
# the magnitudes above the floor. The old floor == scale == p95 had span 0, i.e. a
# binary "top 5% by rank" map (0.5% luminance noise put barriers on 5% of the
# background). Measured on synthetic corpora (5 texture seeds, 128 px): texture-
# only false enclosure >0.5: old 8.3-11.8%, K=2 7.1%, K=3 1.0%; textured disk
# (amp .08) interior >0.5: old 88.9%, K=2 82.7%, K=3 45.6% (floor lands ON the
# boundary). K=2 is the largest K that keeps both inside the recorded ~10% criterion.
INTERIOR_EDGE_NOISE_K: float = 2.0
INTERIOR_EDGE_SCALE_PCT: float = 90.0
JUNCTION_MAX_GAP = 3.0
JUNCTION_T_PERP_TOL = 0.15
AMODAL_MIN_CONFIDENCE = 0.4
AMODAL_MIN_RELATABILITY = 0.5
AMODAL_MAX_THETA = 0.35
AMODAL_MAX_CONN = 0.5
AMODAL_SEARCH_RADIUS = 4.0
AMODAL_SEARCH_RADIUS_MIN_PX = 3.0
COCIRCULAR_R_MIN = 5.0
COCIRCULAR_R_MAX = 200.0
COCIRCULAR_SIGMA_KAPPA = 0.15
COCIRCULAR_SEARCH_RADIUS = 8.0
COCIRCULAR_MAX_PATH_ANGLE: float = math.pi / 6.0
# [STAGE 7 / PHASE 7] `lenses/v2.py` reads JUNCTION_ARM_CLUSTER_TOL with a
# fallback of pi/36 and NO declaration anywhere: the knob existed only in the
# call site.  Declared at the value the fallback already supplied.
JUNCTION_ARM_CLUSTER_TOL: float = math.pi / 36.0
#: [M39B / item 5] THE TURN AMBIGUITY BAND was a module constant in
#: `perception/surface_fragments.py` (5.0 degrees), read straight out of the module: it moved the
#: junction decisions that go into the graph, and NOTHING keyed on it -- not
#: `_FRONTEND_SWITCHES` (it was not a parameter) and not the cache (same argument, `switch_suffix`
#: reads parameters).  Its value was still covered by the source digest, so a cached graph could
#: not be served across a hand EDITED value -- but `PERCEPT_SET` could not set it, and a flag that
#: cannot be set cannot be audited.  Declared here, read from here, and in the switch digest.
TURN_AMBIGUOUS_DEG: float = 5.0
PARALLEL_THETA_TOL = 0.15
PARALLEL_MIN_OFFSET = 0.5
PARALLEL_MAX_OFFSET = 5.0
PARALLEL_SIGMA_THETA = 0.1
CLOSURE_Z_BOOST = 1.4
ALPHA_ATTN = 0.4

CURVATURE_N_SAMPLES = 5
POOL_SHIFT = 2.0
POOL_SCALES = 3
K_IT_SPARSE = 5
IT_OVERLAP_MAX = 0.5
SYMMETRY_RADIUS = 0.3
MIRROR_SIMILARITY = 0.85
SETTLE_MAX_ITERS = 6
SETTLE_STABILITY_EPS = 0.02
SETTLE_TOP_K = 3
BETA_TOP_DOWN = 0.4
BETA_TEMPORAL = 0.2
GAIN_THETA_REDUCTION = 0.3
HYPOTHESIS_MAX_BOXES = 8
ORIENTATION_BEND_THETA_MIN = 0.15
ORIENTATION_BEND_THETA_MAX = 0.80
ORIENTATION_BEND_THETA_CENTER = 0.45
ORIENTATION_JUNCTION_THETA_MIN = 0.80
ORIENTATION_JUNCTION_THETA_MAX = 1.571
ORIENTATION_JUNCTION_THETA_CENTER = 1.20
THETA_GIST_MIN = 0.4
ABSORPTION_MIN_SIM = 0.6
REL_AGREE_W_REF = 0.6
REL_AGREE_W_TGT = 0.4
PARTIAL_OCCLUSION_CREDIT = 0.5
T_JUNCTION_RADIUS = 2.0
CORE_MIN_TOLERANCE = 0.02
CORE_MIN_SIZE = 3
NEGATIVES_PER_MIN = 100
HYPOTHESIS_MATCH_MIN = 0.75
SALIENCY_TOP_FRAC = 0.6
SPATIAL_CELL_MIN = 4.0
MAX_REGIONS = 64
MOTION_BOUNDARY_THRESHOLD = 0.15

# --- [S3/S5] Edge parameter mixture & relational matching constants ---
EDGE_MIX_GAMMA: float = 0.98            # Per-step temporal mass decay (half-life ~34 steps)
EDGE_MIX_MERGE_TOL: float = 1.0         # Bin tolerance for prototype clustering (L-infinity)
EDGE_MIX_MAX_MODES: int = 4             # Maximum joint modes per edge mixture
EDGE_MATCH_USE_CONFIDENCE: bool = False # Match pure relational geometry during MCS
EDGE_PARAM_ONESIDED_SIM: float = 0.5    # Neutral score when exactly one edge has parameters


# --- [B19] Luminance adaptation ---------------------------------------------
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


# --- [B2] Broad cross-orientation suppression & pool normalization ----------
LENS_POOL_NORMALIZE: bool = True
LENS_POOL_PRIOR_MASS: float = 1.0


# [STAGE 7 / PHASE 7] DEAD: declared, read NOWHERE in the tree (grep of
# every .py outside parameters/).  Kept, not deleted: this tree is an
# EXPORT checkout, so a reader may live in the unexported original, and a
# deleted constant would turn that read into a NameError.  Nothing in this
# repository reads it; if you are here because you need it, it was never
# wired.
# --- [B2c] Front-end two-component cross-orientation pool -------------------
B2_COS_ENABLED: bool = False
B2_COS_ALPHA: float = 0.5
B2_COS_SIGMA_ISO: float = 0.3
B2_COS_SIGMA_BROAD: float = 1.2
B2_COS_SIGMA_SF: float = 0.8


# --- [B18] Contrast gain control --------------------------------------------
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


# --- [D1] End-Stopped (Hypercomplex) Lens -----------------------------------
ENDSTOP_FLANK_KAPPA: float = 1.5
ENDSTOP_REL_THRESHOLD: float = 0.15
ENDSTOP_ENERGY_FRAC: float = 0.25
ENDSTOP_DOUBLE_RATIO: float = 0.6
ENDSTOP_EPS: float = 1e-6
ENDSTOP_NMS_MULT: float = 2.0
ENDSTOP_RIM_FRAC: float = 1.0


# --- [B10] Orientation Geometry (Phase & Contrast) --------------------------
ORIENTATION_PHASE_BINS: int = 24
ORIENTATION_CONTRAST_BINS: int = 8
ORIENTATION_C50: float = 0.5


# --- [B11] Motion Direction Population --------------------------------------
MOTION_DIRECTION_BINS: int = 8
MOTION_COHERENCE_BINS: int = 8
MOTION_SPEED_BINS: int = 8
MOTION_TRANSPARENCY_BINS: int = 8
MOTION_C50: float = 0.5
MOTION_RF_SIGMA_PX: float = 3.0


# --- [B20] Texture-Defined Boundary Lens ------------------------------------
TB_SAMPLE_FRAC: float = 0.5
TB_OFFSET_FRAC: float = 1.0
TB_SAMPLE_COUNT: int = 8
TB_MIN_ENERGY: float = 0.01
TB_MIN_DIST: float = 0.1

# --- [Q1] Co-circularity denominator ---------------------------------------
# Two contour peaks are co-circular enough to chain when the deviation of
# the arc through them from its own chord, d*sin(dtheta/2), stays under this
# many MEDIAN WAVELENGTHS. The bound is denominated in the pipeline's own
# local contour scale, so it carries no absolute angular threshold and is
# resolution-free.
#
# 4.0 is derived, not tuned: it is the Nyquist-style criterion that the
# arc's sagitta (kappa*d^2/8 = d*sin(dtheta/2)/4) must not exceed half a
# wavelength, i.e. d*sin(dtheta/2) <= 4*lambda. Measured on 8 real images
# this admits pairs whose implied curvature is below ~1/lambda and rejects
# pairs above it, which is the same separation an angular cap cannot make.
COCIRCULAR_WAVELENGTHS: float = 4.0

# --- Depth / disparity honesty ---------------------------------------------
# binder.Binder._run_binocular_disparity derives EDGE_BINOCULAR_DISPARITY from
# the THIRD component (z) of 3D anchor positions. That z is a scene/depth
# proxy, not a binocular disparity measurement, so by DEFAULT the channel is
# BLOCKED: the edge may only be produced when this flag is explicitly set AND
# genuine 3D anchors exist. Enum value 50 stays reserved and the channel is
# DARK (not silently alive). [ROUND 11 / O4]
BINOCULAR_DISPARITY_FROM_Z: bool = False

# [STAGE 7 / PHASE 7] DEAD: declared, read NOWHERE in the tree (grep of
# every .py outside parameters/).  Kept, not deleted: this tree is an
# EXPORT checkout, so a reader may live in the unexported original, and a
# deleted constant would turn that read into a NameError.  Nothing in this
# repository reads it; if you are here because you need it, it was never
# wired.
# --- [W1] Entity source for the Shape/identity lenses ----------------------
# True  -> entities come from FIELD regions built on PEAK_CHAINs
#          (perception/chain_regions.py). No segmenter, no boundary tracer.
# False -> the legacy segmenter path (observation.get_boundary_polyline).
# [REPRESENTATION MISSION] TRUE, and not as an A/B arm: the legacy path is a
# SEGMENTER, and the mission's rules are "no segmentation or masks, objects
# emergent". The legacy path was also unreachable in practice -- the
# texture-boundary lens's legacy arm requires
# `observation.sample_texture_profile_at`, an API no observation implements,
# so it emitted nothing at all. The field arm measures the same material
# discontinuity on the front end's own planes and is the arm that fires.
# Provenance: rule = "no segmentation or masks"; date 2026-10-20;
# mechanism version representation-v4.
FIELD_REGION_SOURCE: bool = True
# Minimum enclosed area for a closed chain to count as a figure, expressed
# as a FRACTION OF IMAGE AREA rather than absolute pixels, so the gate is
# scale-free: the same criterion applies at 128 and 256 and at any crop.
# 1e-4 of 512^2 is ~26 px2, matching the previous absolute constant.


# --- [B7/B21] Junction Topology & Tolerances -------------------------------
JUNCTION_COLLINEAR_TOL: float = math.pi / 6.0  # radians (30 deg) for T/X collinearity
JUNCTION_STAR_TOL: float = math.pi / 12.0      # radians (15 deg) base tolerance for Star uniformity
JUNCTION_SATURATION_ARMS: int = 4              # Arm count where z saturates to 1.0
JUNCTION_ARM_ALIGN_TOL: float = math.pi / 6.0  # radians (30 deg) arm-orientation alignment tolerance
KAPPA_JUNCTION_RADIUS: float = 2.0


# --- [B8] Opponent Color & Retinex Constants -------------------------------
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


# --- [B13] CurveComplex Enrichment --------------------------------------
CURVE_COMPLEX_PARALLEL_TOL_RAD: float = math.pi / 12.0
CURVE_COMPLEX_TEMPLATE_BINS: int = 8
KAPPA_CURVE_COMPLEX_RADIUS: float = 4.0

# --- [B14] RegionShape (V4/IT Boundary Conformation) --------------------
REGION_SHAPE_CURV_BINS: int = 16
REGION_SHAPE_HIST_LEVELS: int = 8
REGION_SHAPE_AREA_BINS: int = 8
REGION_SHAPE_ASPECT_BINS: int = 8

# --- [B22] Contour self-symmetry ----------------------------------------
SYM_RESAMPLE_N: int = 48
SYM_N_AXES: int = 12
SYM_TAU: float = 0.20
SYM_FOLD_THRESHOLD: float = 0.80
SYM_ISOTROPIC_SPREAD: float = 0.05
SYM_AXIS_UNDEFINED_BIN: int = 12

# --- [B16] ObjectShape Enrichment (aIT Gist/Symmetry) -------------------
OBJECT_SYMMETRY_AXES: int = 8
OBJECT_GIST_BINS: int = 16
OBJECT_GIST_RING_BINS: int = 8

# --- [B17] Illusory Contours & Modal Completion -------------------------
KAPPA_ILLUSORY_MAX_GAP: float = 6.0
ILLUSORY_ANGLE_TOL_RAD: float = math.pi / 12.0
ILLUSORY_MAX_CANDIDATES: int = 1000


# =============================================================================
# STAGE 2: CONJUNCTIVE RELATIONAL VERIFICATION & POLYMORPHIC SCHEMAS
# =============================================================================
# α bounds the maximum relational penalty. At 0.85, relations modulate
# the node-coverage score by at most 15%.
EVIDENCE_ALPHA_CONJUNCTION: float = float(
    os.environ.get("EVIDENCE_ALPHA_CONJUNCTION", "0.85")
)

# [PHASE 5] Null-calibrated conjunction floor for the DEFAULT evidence path.
# The historical 0.85 floor (EVIDENCE_ALPHA_CONJUNCTION) let an uninformative
# edge award 85% of its node coverage merely because both endpoints mapped.
# Phase 5 retires that floor: the relational multiplier's null is 0 (an
# uninformative edge set yields 0 graded similarity), so the default floor is
# 0.0. EVIDENCE_ALPHA_CONJUNCTION is retained for the A/B legacy path only,
# selected when MATCH_NULL_CALIBRATED is False.
EVIDENCE_CONJUNCTION_FLOOR: float = float(
    os.environ.get("EVIDENCE_CONJUNCTION_FLOOR", "0.0")
)

# [ITEM 3 / K2 + BUG-16] RULE K2-LCB, now shipped ON (default on) after
# the O5c mission re-derived the distribution key on the population
# vectors.  The gate's purpose is to stop an element that is as common in
# the negatives as in the positives from carrying mass; with the bins as
# the key, an element that merely straddled a bin edge looked rare, and
# the gate then removed REAL evidence.  With the key on the measurement,
# the gate sees the element it was written to see.
#   MASS_LCB_GATE       RULE K2-LCB: an element gets mass only when the
#                       one-sided 95% Wilson lower bound of its rate
#                       difference (positives vs negatives) beats chance;
#                       z = 1.645 and the sample sizes are the entire rule
#                       -- no tuned threshold. Enforced inside the ONE
#                       shared mass function (memory/distributions.py
#                       _mass_from_counts).
#   EVIDENCE_ONLY_EDGES RULE B16: cores.evidence_score counts each core
#                       edge only by its own graded evidence; unmatched or
#                       ungraded edges count 0, never the 0.85 conjunction
#                       floor.
MASS_LCB_GATE: bool = os.environ.get("MASS_LCB_GATE", "1") == "1"
EVIDENCE_ONLY_EDGES: bool = os.environ.get("EVIDENCE_ONLY_EDGES", "0") == "1"

# Cross-type polymorphic family projection penalty (10% discount)
EDGE_CROSS_FAMILY_PRIOR: float = float(
    os.environ.get("EDGE_CROSS_FAMILY_PRIOR", "0.90")
)

# Two-component structural absence (replaces scalar absence).
# λ_node penalizes unmatched core nodes; λ_edge penalizes verifiable
# core edges that fail to match in Q.
EVIDENCE_LAMBDA_NODE: float = float(
    os.environ.get("EVIDENCE_LAMBDA_NODE", "0.20")
)
EVIDENCE_LAMBDA_EDGE: float = float(
    os.environ.get("EVIDENCE_LAMBDA_EDGE", "0.15")
)


# =============================================================================
# BIOLOGICAL TWO-STREAM FRONT-END (V1 LATTICE & ASSOCIATION CONTOURS)
# =============================================================================
# [Scale-relative front end] The pixel constants below were calibrated at a
# 256x256 reference frame. _front_end_scale(h, w) returns diag/REF, and the
# PIXEL-denominated constants are multiplied by it at use time, so a
# half-resolution image (scale 0.5) uses half the pixel tolerances while the
# Gabor cycles-per-pixel band is DIVIDED by it (same physical tuning).
# Evidence: the A/B/C self-resonance experiment (diagnostics/stage5_gates.py
# `three`) gave resonance(A,B)=0.149 vs resonance(A,C)=0.591 on identical
# images, with mean contour count 36.8 -> 14.9 at half resolution processed
# natively. C high / B low implicates absolute-pixel thresholds, not
# information loss -- exactly what this scaling repairs. Normalised (0-1),
# angular, and count-based constants are unaffected.
FRONT_END_REF_DIAGONAL_PX: float = 362.0386719678744  # sqrt(256^2 + 256^2)
#: [M57 / 3] The soft L3/L4 gate's reach, in front-end pixels: the same 24 px the deleted
#: lattice's "1.5 strides" came to at the 256 reference, now a length on the object.
FE_SOFT_GATE_REACH_PX: float = 24.0
# [M57 / 3] `RETINOTOPIC_GRID_DENSITY` (16) and `RETINOTOPIC_RF_OVERLAP` (1.6) are DELETED with
# `V1RetinotopicLattice`: a fixed 16x16 tessellation of the frame is not a description of the
# image, and the content-anchored nodes (`content_anchored_points`) take their support from the
# content.  The two soft-gate reaches in perception/front_end_mechanisms.py, which were expressed
# as "1.5 lattice strides", are now in the front-end scale those strides were standing in for.
CONTOUR_SIGMA_THETA: float = 0.45
CONTOUR_SIGMA_DIST: float = 3.5
CONTOUR_COS_POWER: float = 2.0
# [ROUND 10 / C5] Audited against the v2 field (diagnostics/_field_calibration.py).
# This constant gates `strength_norm = strength_map / s_ref`, a NORMALISED
# Gabor-energy fraction in [0, inf) -- NOT an integration/driving value -- so the
# v2 (modulatory-field, sub-pixel-beam) change does not move its units. Rule:
# ridge seeds are the local maxima whose normalised strength reaches this
# fraction of the interior p99.5 reference; 0.12 keeps real ridges while the
# interior-percentile normalisation already removes the border artifacts.
CONTOUR_STRENGTH_THRESHOLD: float = 0.12
CONTOUR_MIN_LENGTH: int = 12
CONTOUR_MAX_TRACING_STEPS: int = 350
CONTOUR_MAX_SEEDS: int = 180
# [Front-end fix 2026-10-10] The reflect-padded convolution of the LOWEST-SF
# Gabor kernel manufactures spurious energy ridges at ~3*sigma_x inside the
# frame border. A global-max normalisation then lets those artifacts set the
# reference, diluting real objects below CONTOUR_STRENGTH_THRESHOLD: on the
# synthetic zoom sweep a disc at r<=0.20 of a 256^2 frame produced ZERO
# contours. Normalise against this percentile of the INTERIOR (border margin
# = the lowest-SF kernel's support radius) instead.
CONTOUR_INTERIOR_PERCENTILE: float = 99.5
# Absolute floor for the interior-percentile reference. A percentile alone has
# no notion of "is there any structure at all": on a uniform field it happily
# normalises numerical noise into ridges (measured: a blank 256^2 frame gives
# interior p99.5 = 6.9e-07 yet produced 180 contours). The separation from real
# structure is ~6 orders of magnitude (hardest small object: 2.75e-01), so any
# value between ~1e-5 and ~1e-2 is safe; 1e-3 is used.
# [ROUND 10 / C5] Audited against the v2 field (diagnostics/_field_calibration.py):
# this gates the ABSOLUTE interior p99.5 of raw Gabor energy, not an
# integration/driving value, so its units are unchanged by the v2 field formula.
# Same noise-floor rule as PEAK_MIN_INTEGRATION_ABS: sit above the structure-free
# maximum, far below the weakest real object.
CONTOUR_MIN_ABS_STRENGTH: float = 1e-3


# --- recovered from the original parameters.py (audit repair) ---
_OLD_THETA_SIM = 0.7


# --- recovered from the original parameters.py (audit repair) ---
_OLD_THETA_SIM_CONSENSUS = 0.8

# [Phase 2 / contour field] V1/V2/V4 field parameters.
# Declared here so they are auditable and tunable rather than buried as
# getattr defaults inside perception/contour_field.py.
PEAK_RIDGE_SPACING_FRAC: float = 1.0
# Relative peak gate (fraction of the summed-integration maximum).
PEAK_MIN_INTEGRATION_FRAC: float = 0.15
# Absolute peak gate. A relative threshold alone normalises float noise
# against itself and lets a structure-free frame through; this is the
# gate-1 analogue of CONTOUR_MIN_ABS_STRENGTH.
# Re-measured after the wide-context (cocircular) term became MODULATORY rather
# than additive (contour_field v2) and the beam steps became sub-pixel/equal-
# arc-length. Synthetic corpus, 256^2: blank grey interior max 1.7e-4, blank white
# interior max 3.4e-4, structured (arc+bar) interior max 6.37 (was 1.99e1 with the
# additive term). The floor is set near the blank/real geometric mean
# (sqrt(3.4e-4 * 6.37) ~ 0.047 -> 0.05): strict on structure-free frames,
# inert on real frames (carried by the relative term).
# [U25 LEAD 2 / F1-F3 RE-DERIVATION] Re-derived after the association-field beam
# became MODULATORY (F1: bent-beam total-turn distribution; F3: energy-weighted
# end-stop mean) changed the integration scale. Field calibration (v6): blank
# white interior max 3.98e-5, structured (arc+bar) interior max 1.08257, blank
# peaks 0 / structured peaks 116. Re-derived floor = geometric mean:
# sqrt(3.98e-5 * 1.08257) = sqrt(4.309e-5) ~ 0.0066 (was sqrt(3.4e-4 * 6.37) ~ 0.047
# -> 0.05, now stale). Behavioural re-check: PASS (blank rejected, structure
# admitted). Floor lowered accordingly.
# [U26 RE-DERIVATION, v7 field] The v6 calibration does NOT reproduce on the
# shipped `_FIELD_FORMULA_VERSION = 7` field (U25 excised the border gate, made
# the curvature denominator `hypot(x_fwd-x_bwd, y_fwd-y_bwd)` and moved the
# curvature floor to `I >= min_integration`), which changed the integration
# scale back to (and beyond) the round-10/B values.  Measured on v7, 256^2,
# `diagnostics/_round10_B_rederive.py`:
#     blank grey 1.72e-4,  blank white 3.52e-4,  structured 6.515 (32 peaks)
# geometric mean(blank white, structured) = sqrt(3.517e-4 * 6.515) = 0.0479
# i.e. the round-10/B value the v6 note dismissed as "stale".  The shipped
# 0.0066 sat 7.3x below the measured geometric mean and its recorded v6
# justification does not hold on v7.  The floor is set to the geometric mean,
# as this file's own documentation (and the U26 directive) requires:
# sqrt(3.517e-4 * 6.515) ~ 0.048.  136x above the blank-frame interior max,
# inert on every frame whose I_max exceeds 0.32 (the relative term governs),
# which is every occlusion scene in the U24 corpus; and above the blank-frame
# max for structure-free frames, which is the gate's whole purpose.
PEAK_MIN_INTEGRATION_ABS: float = 0.048
COCIRCULAR_WIDE_SIGMA_FRAC: float = 2.0
COCIRCULAR_WEIGHT: float = 0.25
ENDSTOP_MAX_RADIUS_FRAC: float = 2.0

# -----------------------------------------------------------------------------
# [U30 R-D3] CONSTANTS for the endstop chord gate and the noise-floor statistic
# -----------------------------------------------------------------------------
# k for the endstopped-MAP floor: a sample is evidence only if the channel's
# own map slice clears max(med + k*MAD, EPS_Q).
ENDSTOP_ENERGY_K: float = 3.0
# eps_q = the analytic-null branch of D1 v2 (ONE null discipline for both):
# white input noise of std (1/255)/sqrt(12) quantised at 8 bits, propagated
# through unit-L2 kernels: response std = (1/255)/sqrt(12) per quadrature;
# the along-bar difference (c - f_long) of two independent responses has
# std sqrt(2) times that.  eps_q is the Rayleigh 99.9% level of that difference:
# sqrt(2) * (1/255)/sqrt(12) * sqrt(-2*ln(1e-3)) ~= 5.95e-3.
# The evidence plane is the endstopped MAP (compute_endstopped_map's rel_best),
# in the map's own units, and the MAD is the RAW median absolute deviation
# (NOT sigma-consistent, no 1.4826 factor).
ENDSTOP_EPS_Q: float = 0.00595069462503979
CURVATURE_MAX_RADIUS_FRAC: float = 2.0

# --- [A5] Peak & chain anchor base ------------------------------------------
# Anchors for the field pipeline are computed from position in the field's
# peak list, so any lens can reference a peak without a lookup table.
# Well above any pipeline-internal anchor counter: the region allocator and
# the binder's synthetic anchors (hash_64 values) live in the tens of
# millions at the very highest image counts we have observed, so 1e9 keeps
# the two spaces disjoint by a wide margin.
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

# --- [ROUND 10 / ITEM E] Assembly contract runtime (additive) ---------------
# Pipeline-owned fast store retention: an episode may be dropped once every
# node it recorded is covered by a live concept whose support reached this.
ASSEMBLY_EPISODE_MIN_SUPPORT: int = 2
# Minimum member-set overlap for two live concepts to be recorded as competing
# assemblies (the overlap-link cache).
ASSEMBLY_OVERLAP_MIN: float = 0.25
# [STAGE 7 / PHASE 7] DEAD: declared, read NOWHERE in the tree (grep of
# every .py outside parameters/).  Kept, not deleted: this tree is an
# EXPORT checkout, so a reader may live in the unexported original, and a
# deleted constant would turn that read into a NameError.  Nothing in this
# repository reads it; if you are here because you need it, it was never
# wired.
# Label members MAY assist activation/completion during the build/test phase.
# DECLARED CHEAT: every number produced while a label member is present is
# tagged "label-assisted".
ASSEMBLY_LABEL_ASSIST: bool = True

#: [L3] Content-token spine (mutual-best successor/predecessor + chain families).
FE_L3_SPINE: bool = False
#: [L4] Content-token junctions (vertices and occlusion T-points).
FE_L4_JUNCTIONS: bool = False
#: [L4] Corner turn threshold (degrees) for a CONTOUR_PEAK to count as a
#: vertex: the chain tangent must turn this far against a chain-neighbour.
#: Pre-registered from the tracer calibration (consecutive-peak angle q0.90).
L4_CORNER_TURN_DEG: float = 45.0
#: [T4/PART1] Sub-pixel peak localisation. When True, CONTOUR_PEAK token
#: positions are refined by parabolic interpolation on the response field
#: (the integration channel at the peak's argmax (theta, sf) cell) rather
#: than the integer grid site. The anchor identity stays the grid site; only
#: the (x, y) written to the position map is sub-pixel. Default OFF until the
#: event-token survival gate is measured.
FE_SUBPIXEL_PEAK_POS: bool = False
#: [L4] Corner de-duplication radius (px): two detected corners closer than
#: this are one vertex (a box corner often carries two nearby turning peaks).
L4_CORNER_DEDUP_PX: float = 8.0

#: [L6] Weisfeiler-Lehman structural address (k=1,2,3) on kept relation families.
FE_L6_ADDRESS: bool = False

# ---------------------------------------------------------------------------
# [PART 1] Soft gates -- replace hard pass/fail cut-offs with graded weights.
# Default OFF until the final check turns the winning flags ON.
# ---------------------------------------------------------------------------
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
#: [1c] DEV-derived SHIFT of the soft-gate ramp centre (in normalized-signal
#: units) so the total weight over DEV scenes matches the old hard-gate
#: emitted edge count.  Derived once on DEV; applied when the soft gate is
#: on.  Replaces the old global multiplier (x0.785): a centre shift keeps a
#: perfect edge at weight 1.0 while matching the total.
FE_SOFT_GATE_CENTRE_SHIFT: float = 0.0

# ---------------------------------------------------------------------------
# [PART 2] Vector structural address (replaces exact-hash MATCH with cosine).
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# [MISSION 15] PLACEMENT ON REAL PLACES.  Every switch below is DARK; with all of
# them off the tree computes exactly what Mission 14 left it computing.
# ---------------------------------------------------------------------------

#: [M15 / item 2] SLOT ADMISSION.  `slots_for_candidate` sorts a node's incident
#: placement edges by (class name, neighbour id), appends the slots it cannot
#: check, and TRUNCATES to SLOT_CAP = 8 -- while `TARGET_K = 16`, so half the
#: edges the builder made are never looked at, and which half is decided by node
#: id.  With this on, the CHECKABLE slots are admitted first and the uncheckable
#: ones only fill what is left; the order inside each group is a stated
#: reliability rule (smallest residual first = the most reliable evidence first),
#: ties broken by (class, neighbour id).  Nothing about the estimator changes.
PLACEMENT_SLOT_ADMIT_CHECKABLE_FIRST: bool = os.environ.get(
    "PLACEMENT_SLOT_ADMIT_CHECKABLE_FIRST", "0") != "0"

#: [M15 / item 2] COUNT JUDGED SLOTS, NOT SLOTS.  `plus_score(normalise=True)`
#: divides by `len(slots)` and `min_judged` compares `len(slots)`, and BOTH
#: include the slots whose residual is None (unmapped neighbour, missing payload
#: edge, missing frame).  So "the mean over the slots this pair judged" is really
#: the mean over the slots it mentioned, and "refuse a pair that judged fewer
#: than k" refuses on a count that includes evidence that does not exist.  On,
#: both count only slots with a residual.
PLACEMENT_SLOT_COUNT_JUDGED: bool = os.environ.get(
    "PLACEMENT_SLOT_COUNT_JUDGED", "0") != "0"

#: [M15 / item 5c] AN EMPTY BIN IS NEUTRAL, NOT THE PRIOR RATIO.  `fit_llr` gives
#: a bin with no samples of either population log((N_wrong+12)/(N_true+12)),
#: which is POSITIVE whenever the wrong sample outnumbers the true one -- i.e.
#: "we have never measured here" is read as "this residual is evidence FOR the
#: match".  13 of 24 shipped bins sit at that constant (+0.5966).  On, a bin with
#: no TRUE and no WRONG sample is 0.0 (neutral) and a bin with one side empty
#: takes the nearest non-empty bin's value (the wrong-mean reading) instead of the
#: prior.  Off, the shipped arithmetic is untouched.
PLACEMENT_LLR_EMPTY_BIN_NEUTRAL: bool = os.environ.get(
    "PLACEMENT_LLR_EMPTY_BIN_NEUTRAL", "0") != "0"

#: [M15 / item 5b] A MINIMUM COUNT PER BIN, and the smoothing applied before the
#: log ratio.  A bin whose (true + wrong) count is below this is treated as EMPTY
#: (see above), so a bin resting on one or two observations cannot produce a
#: confident LLR.  0 = the shipped behaviour (no minimum).
PLACEMENT_LLR_MIN_BIN_COUNT: int = int(os.environ.get(
    "PLACEMENT_LLR_MIN_BIN_COUNT", "0"))

#: [M15 / item 6] NO CHECKABLE EDGE = NEUTRAL.  A pair whose two nodes are BOTH
#: degree-0 in the placement graph has no relation to check; today
#: `_relational_agreement` returns 0.0 for it, so the pair's quality is
#: `s*(1-beta)` -- a systematic PENALTY for having no structure, on a corpus
#: where most nodes are degree-0.  On, such a pair takes its OWN appearance `s`
#: in place of the relation score, in the assignment, in the swap objective and in
#: the final prune (one helper, three call sites).  A connected pair is untouched,
#: so a perfectly agreeing connected pair still scores at least the
#: appearance-only value it would have scored as an isolated one.
MATCH_DEGREE0_PAIR_USES_APPEARANCE: bool = os.environ.get(
    "MATCH_DEGREE0_PAIR_USES_APPEARANCE", "0") != "0"

#: [M15 / item 9] THE REFINEMENT BUDGET.  `MATCH_ALIGN_MAX_PAIR_EVALS` is charged
#: per relational evaluation, and one refinement matrix over two ~600-node graphs
#: is 360 000 evaluations, so the budget (200 000) is exhausted INSIDE the first
#: round.  On, the budget is scaled at call time by the number of POSITIVE
#: similarity cells (`max(configured, cells) * MATCH_ALIGN_BUDGET_CELL_FACTOR`), so
#: the rounds a pair is entitled to do not depend on how big its graphs are.
MATCH_ALIGN_BUDGET_SCALES_WITH_CELLS: bool = os.environ.get(
    "MATCH_ALIGN_BUDGET_SCALES_WITH_CELLS", "0") != "0"
MATCH_ALIGN_BUDGET_CELL_FACTOR: float = float(os.environ.get(
    "MATCH_ALIGN_BUDGET_CELL_FACTOR", "1.0"))

# =====================================================================================
# [M60 / PART 5] VARIABLE SIMILARITY INSIDE ONE VIEW-PAIR -- the correspondence layer
# =====================================================================================
# A row-relative score is trusted only when the best cell beats the runner-up by MORE
# than MATCH_ROW_MARGIN and clears MATCH_ROW_FLOOR; otherwise the row ABSTAINS.  An
# abstaining row contributes no correspondence -- it does not delete its nodes and it
# does not rescale anything.
#
# THE SCALE RULE, and it is the reason this is safe to add: the row decision chooses
# the ALIGNMENT only.  The pair score stays absolute and calibrated (one ruler across
# objects and views).  A row that abstains leaves its nodes in the mapping at ZERO
# node credit, so their PLACEMENT still votes.
#
# DEFAULT OFF.  With the flag off nothing in this file is read on the scored path, so
# the shipped score is bit-identical -- tests/test_m60_p5_correspondence.py pins that.
MATCH_CORRESPONDENCE: bool = os.environ.get("MATCH_CORRESPONDENCE", "0") != "0"
#: [M61 / STEP 5b] WHAT AN ABSTENTION IS CHARGED AS.  Pre-registered in
#: Topology/M61_STEP5B_RULE.md (committed before the implementation).  An abstention is the
#: ABSENCE OF A MEASUREMENT, not evidence about the object, so it must never be charged as
#: missing structure and must never be rewarded either.
#:
#:   "off"        shipped path.  No abstention charge; the flag above is independent.
#:   "exclude"    THE RULE.  The node is never deleted; it and every edge with an abstained
#:                endpoint leave the node/edge NUMERATOR and the node/edge DENOMINATOR, and the
#:                pair score is multiplied by the measured share (measured mass / full mass) so
#:                a candidate cannot lift its score by refusing to judge.
#:   "delete"     rejected reading, kept only for the record: the node loses its correspondence
#:                and is charged as missing structure.
#:   "keep_zero"  rejected reading, kept only for the record: the node stays but earns nothing
#:                while the mass stays full -- also charged as missing structure.
#:
#: DEFAULT "off": nothing below the alignment is read and the score is bit-identical.
MATCH_CORRESPONDENCE_CHARGE: str = os.environ.get("MATCH_CORRESPONDENCE_CHARGE", "off")

#: [M61 / STEP 5d] THE DISTINCT-BUT-WEAK ROW.  Pre-registered in Topology/M61_STEP5D_RULE.md,
#: committed and pushed BEFORE the implementation.  A row that clearly separates but whose best
#: cell is weak is kept as a correspondence -- in the mapping at ZERO node credit, with its
#: incident edges MEASURED -- instead of being dropped at chance.  Ambiguous rows still abstain and
#: stay unmeasured per the 5b rule; the two decisions never stack.
#:
#: Measured need, from STEP 5c.d: on the identity pair the gate abstained on 32-40% of rows, 100%
#: of them `flat`, and 92-97% of the abstained rows had the CORRECT node as their best cell.
#: DEFAULT OFF, and with it off not one statement of the classifier's keep-branch runs.
MATCH_KEEP_DISTINCT: bool = os.environ.get("MATCH_KEEP_DISTINCT", "0") != "0"
#: the distinctness margin, in units of the ROW'S OWN null spread (MAD-based).  1.0 means the best
#: cell must beat the runner-up by one robust standard deviation of the row itself.  Relative to
#: the row, so it never rescales anything.
MATCH_DISTINCT_MARGIN_UNITS: float = float(os.environ.get("MATCH_DISTINCT_MARGIN_UNITS", "1.0"))
#: a floor on that spread, so a row of identical cells cannot divide by zero and be called distinct.
MATCH_DISTINCT_SPREAD_FLOOR: float = float(os.environ.get("MATCH_DISTINCT_SPREAD_FLOOR", "0.001"))
#: [M60 / PART 7] Emit the chromatic reading as its own class.  `DENSE_FIELD_CHROMA` has been
#: registered (slots, axes, range, circular cycle) with NOTHING ever emitting it -- a class
#: that cannot be scored, calibrated or accounted for.  With this off the lens returns exactly
#: what it returned before and every stored field, cached graph and earlier number is
#: untouched; with it on each node that measured a chromatic reading emits ONE extra detection
#: at the SAME place, so a physical place stays one node while both readings travel.
DENSE_FIELD_CHROMA_EMIT: bool = os.environ.get("DENSE_FIELD_CHROMA_EMIT", "0") != "0"
#: how far the best cell must beat the runner-up, in similarity units
MATCH_ROW_MARGIN: float = float(os.environ.get("MATCH_ROW_MARGIN", "0.10"))
#: the best cell must clear this or the whole row is too weak to commit
MATCH_ROW_FLOOR: float = float(os.environ.get("MATCH_ROW_FLOOR", "0.20"))

#: [M15 / item 3] THE PLACE ENDPOINT LIST.  Filled from the repeatability atlas
#: (`Topology/results/placement/m15_atlas.json`, `place_lenses`), never by hand
#: here: the atlas is the artifact that names a lens a PLACE because it re-detects
#: under a view change, and this parameter exists so the choice travels with the
#: run instead of being re-typed.  Empty = the flag is unusable (the builder
#: raises).  Ridge places enter only ACROSS the ridge (that is what
#: PLACEMENT_RIDGE_ACROSS_ONLY is for).
PLACEMENT_M15_PLACES: bool = os.environ.get("PLACEMENT_M15_PLACES", "0") != "0"
#: Item 1's measured answer (Topology/results/placement/m15_atlas.json, 90 cells:
#: 6 synthetic + 3 real photographs x 5 exact transforms x 2 configurations).
#: THE PLACE-LENS BAR, stated before the measurement: a lens is a place when, under
#: the M15 configuration, >= 50% of its nodes are re-detected within 2 px of the
#: exact transformed anchor (definition (i)) AND >= 50% of those carry the SAME
#: quantised signature (definition (ii)).  Both were reported per lens; identity
#: is required because the matcher pairs (lens, signature) classes, so a lens that
#: re-detects but re-signs is an attribute, not a place.
#:
#: Measured: Blob (n=11,977, i@2 0.938, ii@2 0.592), BoundaryArc (n=7,998,
#: 0.933 / 0.548, ridge: along 0.09 px, across 0.27 px), CornerPoint (n=1,291,
#: 0.891 / 0.543).  Everything else fails, including ALL FIVE tiling lenses of the
#: frozen eight-lens whitelist -- Orientation 0.403/0.056, Texture 0.281/0.086,
#: Color 0.205/0.116, Contour 0.092/0.016, Boundary 0.266/0.089 -- and under the
#: DEFAULT configuration no lens at all clears the bar (best i@2 = 0.088).
#: [M37 / A2] Complexity as the participation ratio of the segment-direction marginal
#: (`perception/observation_2d._shape`) instead of the total absolute turn.  Off by
#: default: the turn total is what every shipped number was measured with.
BOUNDARY_COMPLEXITY_PARTICIPATION: bool = False

#: [M38 / 1a] THE DOOR READS THE DENSE WIRING.  Off by default: every shipped pair score is
#: measured with the places-only view, and with this off `pair_score` is byte-for-byte the
#: number it was.  On, the door keeps its alignment on the places (unchanged kernel, unchanged
#: formula), extends the correspondence to the dense population through the places that own it,
#: and credits every dense relation (DENSE_IN_PLACE, DENSE_PROXIMITY) and every place->place
#: relation (SOURCE_FRAME_PLACEMENT) ONCE through the same typed edge credit the graph already
#: uses -- the registered EDGE_DENSE_PLACEMENT class, compared in the source node's own frame.
#: No new weight is introduced: the credited relations enter the numerator and the denominator
#: the door already balances, so the formula is the shipped one over a larger set of relations.
PLACEMENT_DOOR_DENSE_WIRING: bool = False

#: [M40 / 3a] THE CONTENT-ANCHORED CORRESPONDENCE, as a SECOND dense arm.  Off, the dense
#: correspondence is the geometric one M39 shipped: inside each matched place pair, the nearest
#: dense partner in the place's own frame (`EDGE_DENSE_PLACEMENT` slots), limited to half a bin.
#: On, the partner is chosen by its DENSE_FIELD CONTENT under the registered kernel, one-to-one,
#: with the same place-relative geometry as a GATE (the gate's limit is `dense_match_limits()`,
#: unchanged) -- so the arm changes WHICH node pairs are compared, never the mass, never the
#: kernel, never the gate's ruler.  It is a second arm, not a replacement: with this off the
#: geometric arm's numbers are byte-identical, and both arms are read from ONE alignment.
PLACEMENT_DENSE_CONTENT_MATCH: bool = False

#: [M39B / item 6c] WHICH TRANSFER THE ONE GREY USES.  `perception.filters.linear_grey` is the
#: single definition every lens reads (`opponent_channels`, `lenses.keypoints._gray`,
#: `matching.placement_shape._gray`, `matching.placement_edges.node_frames_keypoint`).  The
#: shipped reading is linear light ("linear"); "lstar" applies the CIE lightness curve to the
#: same luminance, which is what a perceptual reading would use.  It exists so arm D of the read
#: is ONE FLAG: it is not run before step 7, and every pinned score is measured under "linear".
GREY_FORM: str = os.environ.get("GREY_FORM", "linear")
#: [M39B / item 1] THE DENSE JOIN: WHO OWNS A DENSE NODE, AND HOW A PARTNER IS CHOSEN.
#:
#: `PLACEMENT_DENSE_OWNER_PLACES` -- "all" attaches a dense node to the nearest place in the
#: WHOLE place population (the lattice that covers the image); "payload" keeps the M38/M39
#: behaviour of attaching it to the nearest place that happens to appear in the SPARSE payload.
#: Measured on the audit pair (apple1-035-045 vs apple1-022-000): the payload names 457 of the
#: 1,607 places, the median dense-to-owner offset is 10.06 px under "payload" and 3.73 px under
#: "all", and the in-place DISTANCE slot (the quantity the correspondence compares) has a median
#: of 8.28 units under "payload" and 2.12 under "all".  An owner 30 px away is not "the place the
#: node attaches to"; it is the place that happened to be written down.
PLACEMENT_DENSE_OWNER_PLACES: str = os.environ.get("PLACEMENT_DENSE_OWNER_PLACES", "all")

#: `PLACEMENT_DENSE_CORRESPONDENCE` -- how a dense node of A is paired with one of B inside a
#: matched place pair.  "geometry" is the M39 rule: nearest partner in the place's own frame,
#: ADMITTED ONLY IF EVERY SLOT IS WITHIN HALF A BIN.  "content" pairs by the DENSE_FIELD kernel
#: (the quantity the node HOLDS) and leaves the geometry as the RELATION that is then credited.
#:
#: [M39B / item 1] THE GATE WAS A REPEATABILITY REQUIREMENT IN DISGUISE, and the design says a
#: dense node needs none: "a dense node needs no repeatability of its own; it is carried by the
#: place it attaches to".  Half a registered bin of the in-place vector is a demand that the node
#: repeat its own view-relative POSITION to 0.13 rad and 0.5 scale units, and it measured 11
#: correspondences out of 1,394/1,472 nodes on the audit pair; a `DENSE_PROXIMITY` relation needs
#: BOTH endpoints corresponded, so 0 of 4,666 relations could be credited.  The limit survives as
#: a QUALITY COUNT (`n_inside_limit`), not as an admission test.
#:
#: Choosing by content makes the CONTENT credit circular (the kernel would be credited on the
#: pairs it picked), so with "content" the dense content credit is reported and NOT charged: one
#: measurement, one charge.  The wiring credit (in-place and proximity geometry) is then a
#: genuine, independent measurement -- exactly how the sparse layer works (align by content,
#: credit the relations).
PLACEMENT_DENSE_CORRESPONDENCE: str = os.environ.get("PLACEMENT_DENSE_CORRESPONDENCE", "anchor")

#: [M44 / 1] `PLACEMENT_DENSE_CORRESPONDENCE = "anchor"`: a dense node of A may be paired only with
#: a dense node of B that is owned by its ANCHOR's partner place, or by that partner's immediate
#: neighbour (`matching/placement_join.match_dense_anchor_one_to_one`).  Content still chooses, the
#: position is still compared in the anchor's own frame, and the correspondence is still one-to-one
#: over the same mass.  Measured on the five pinned pairs: paired 348 -> 614 (same-object) and
#: 429/460 -> 1,026/834 (cross-class), charged 735 -> 1,175; the joined scores rise on every pair.

#: [M44 / 2] `PLACEMENT_DENSE_CHARGE_PAIRED` -- THE MASS OF THE DENSE TERM.  Off, the denominator is
#: every dense relation on both sides, including the ones the correspondence never reached (6,929 of
#: 11,686 on the pinned same-object pair).  That makes the dense score a function of how much TEXTURE
#: the two views contain: the same-object pair holds the most dense relations on the pinned list, so
#: it pays the most mass and, with the shipped rule, scored LOWER than the same-class pair
#: (0.1684 vs 0.1743) -- the ordering the design needs was inverted by its own denominator.  On, a
#: relation is charged only if BOTH of its endpoints could be paired, and the mass is the number of
#: relations the layer could actually charge.  `mass_all` and `coverage` are still reported, so the
#: shrinkage is visible rather than silent.
PLACEMENT_DENSE_CHARGE_PAIRED: bool = True

#: [M42 / 2a] THE NODE TERM CHARGED PER SIDE, WEAKER SIDE TAKEN.  The shipped node term is
#: `2*credit/(|A|+|B|)`, which is algebraically the HARMONIC MEAN of the two sides' own
#: conservation fractions `credit/|A|` and `credit/|B|` -- a weaker-side rule already, but one whose
#: value still moves with the candidate's own place count.  On, the term is the MINIMUM of the two
#: fractions, scaled by the same node mass and divided by the same denominator as the shipped
#: expression:
#:
#:     shipped :  score = (H*(|A|+|B|) + 2*w*edge_credit) / (|A|+|B| + edge_mass),  H = 2*credit/(|A|+|B|)
#:     per-side:  score = (m*(|A|+|B|) + 2*w*edge_credit) / (|A|+|B| + edge_mass),  m = min(credit/|A|, credit/|B|)
#:
#: THE ALGEBRA THAT MAKES THE TWO ARMS COMPARABLE: H*(|A|+|B|) == 2*credit exactly, so the
#: shipped numerator's node part does NOT depend on how the credit is split between the sides;
#: the per-side numerator's node part is credit*(|A|+|B|)/max(|A|,|B|), which does.  Both are
#: divided by the same (|A|+|B| + edge_mass), so the per-side rule softens -- it does not remove --
#: the charge a candidate pays for its own place count (a test pins the arithmetic; M42/Part 1
#: measures what is left).
#:
#: Nothing else moves: same alignment, same edge term, same masses, same weight.  Off, the
#: expression above is not evaluated and every number is byte-identical.
PLACEMENT_NODE_PER_SIDE: bool = False

#: [M42 / 2b] THE SCORER'S OWN CREDIT RECORD.  On, every pair score carries the pieces it was made
#: of -- the credit, BOTH sides' node counts, the harmonic and the per-side node terms, the edge
#: credit and mass, the weight -- so either arm can be rebuilt from the record without rescoring.
#: Written whenever `PLACEMENT_NODE_PER_SIDE` is on; off, no record is built.
PLACEMENT_SCORER_RECORD: bool = False

#: [M40 / 4] THE b* AXIS GETS ITS OWN BIN EDGES.  `describe` binned b* with a*'s quantiles (the
#: two chromatic directions of the same plane, measured on different distributions).  On, the
#: b* keys are read from `matching/placement_bag_edges_bstar.json` -- a SEPARATE file, so the
#: committed ruler is untouched -- and off, every block is the block M35 wrote.
PLACEMENT_BAG_BSTAR_EDGES: bool = False

#: [M40 / 5] THE SHAPE GROUP'S TWO DEFECTS.  (a) `graded_matrix` standardised every linear axis
#: by 1.0 instead of by its registered `RANGES[j]`; (b) `curvature_matrix` gave its four curvature
#: columns the first four registered WEIGHTS (resp/var_x/var_y/eigratio) instead of their own.
#: On, both read the registered numbers; off, every SHAPE number is the one this tree shipped.
PLACEMENT_SHAPE_SPANS: bool = False

PLACEMENT_M15_PLACE_LENSES: Tuple[str, ...] = ("Blob", "BoundaryArc", "CornerPoint")
#: [M15 / item 4] THE TRUTH RULE.  A true pair counts only when both nodes are
#: place lenses of the SAME lens within tolerance (across-ridge only for ridge
#: lenses), instead of "any two nodes within 1 px".  Off, the M12/M13 rule stands,
#: and every rate computed under the new rule must be reported beside the old
#: count so a shrinking denominator is never read as progress.
PLACEMENT_M15_TRUTH_RULE: bool = os.environ.get(
    "PLACEMENT_M15_TRUTH_RULE", "0") != "0"

# =========================================================================
# MISSION 16 -- a place must stay recognisable across a rotation.
# =========================================================================
#: [M16 / the verified mechanism] `lenses/keypoints.py::signature_of` writes
#: class_ = the DISPLAY lens name ("CornerPoint"/"Blob"/"BoundaryArc"), which is not a
#: key in core/registries (every other lens writes UPPER_SNAKE: CORNER, BOUNDARY,
#: COLOR ...).  So `get_similarity_ranges` is None and `core/types.py:494-496`
#: returns 0.0 unless the quantised tuples are EQUAL, in which case line 492-493
#: returns 1.0.  THETA_BINS = 12 over pi, so a 15 deg rotation is exactly one bin:
#: the identity of a place is a bit.  ON, the three keypoint classes get a
#: constitution (core/keypoint_classes.py) and the same tuple is compared by the
#: graded kernel every other class uses.
KP_GRADED_SIMILARITY: bool = os.environ.get(
    "KP_GRADED_SIMILARITY", "0") != "0"
#: [M16] The theta tuning width for the BINS-ONLY reading, in UNITS OF SIGMA_theta
#: BINS (sigma = span/3): "narrow" = span 3 bins -> sigma 1 bin = 15 deg; "wide" =
#: span 12 -> sigma 4 bins = 60 deg.  Measured on FIT by
#: Topology/placement_m16_similarity.py (mean AUC over 0/5/15 deg/1.15x, synthetic
#: images): narrow 0.942, wide 0.946 -> "wide".
KP_GRADED_VARIANT: str = os.environ.get("KP_GRADED_VARIANT", "wide")
#: [M16] The POPULATION arm's tuning (core/keypoint_classes.POPULATION_SPECS).
#: Measured on FIT, same cells: theta-sigma 1 bin with weights (8,1,1) 0.942;
#: (4,1,2) 0.956; theta-sigma 2 bins (8,1,1) 0.952; **theta-sigma 2 bins (4,1,2)
#: 0.959** -> "theta2-balanced".  This is the arm the mission ships.
KP_GRADED_POP_VARIANT: str = os.environ.get(
    "KP_GRADED_POP_VARIANT", "theta2-balanced")
#: [M16] THE POPULATION ARM.  ON, a keypoint carries the graded activity vector of
#: its theta / coherence / scale (core/keypoint_classes.population_of) and the
#: similarity is the chance-corrected overlap of those vectors -- sub-bin
#: resolution, not just a graded per-bin penalty.  Requires KP_GRADED_SIMILARITY
#: (the axes must be registered) and is refused otherwise, loudly.
KP_GRADED_POPULATION: bool = os.environ.get(
    "KP_GRADED_POPULATION", "0") != "0"
#: [M37 / 2b, M38 / A1] THE THREE CONTINUOUS POPULATIONS THE LENSES CARRY, SHIPPING ON.
#: `core/registries.py` declares graded axes for ORIENTATION (theta on its 24-bin pi-cycle, the
#: elongation, the position class), TEXTURE (roughness on the emitter's own log quantiser, isotropy)
#: and COLOR_LEGACY (the opponent triple L, a, b behind the raw-RGB key), and the three emitters
#: attach the payload.  M37 shipped this OFF and measured what it buys; M38's owner ruling ("we do
#: not care if something moves, as long as it is a valuable positive mechanism") turns it ON:
#:
#:   measured with the payload (apple/4 090-022 x apple/8 090-000, content top-k at k=8):
#:   COLOR_LEGACY keeps 8.8% of pairs, TEXTURE 6.2%, ORIENTATION 21.8%, and recall@8 of every
#:   node's best partner is 1.000 in all three; 95.6-100% of nodes have a best partner above 0.8.
#:   With the payload absent the content kernel cannot rank those classes at all and keeps 100%
#:   of pairs (M43/2c: 114 of 114 colour nodes unrankable).
#:
#: THE PRICE IS A REPRESENTATION CHANGE, RECORDED NOT HIDDEN: the binder groups on the graded
#: similarity, so the graph itself moves -- every one of the 40 digest cells changes its node set
#: (+3% nodes overall).  The re-baselined digest is `Topology/results/placement/m38_digest_on.json`
#: and the movement against M37's baseline is in `Topology/M38_REPORT.md`.
#:
#: The flag survives as an escape hatch: `PLACEMENT_GRADED_POPULATIONS=0` restores the M37 reading
#: exactly (that is what makes the movement measurable rather than asserted).
PLACEMENT_GRADED_POPULATIONS: bool = os.environ.get(
    "PLACEMENT_GRADED_POPULATIONS", "1") != "0"
#: [M16] QUALITY BAR 6: the LLR table must be shippable.  ON, `fit_llr` applies a
#: monotone (pool-adjacent-violators) constraint after the empty-bin rule, so the
#: table is non-increasing in |residual| by construction and no bin can hand an
#: empty region positive credit.
PLACEMENT_LLR_MONOTONE: bool = os.environ.get("PLACEMENT_LLR_MONOTONE", "0") != "0"
#: [M16 / bar 5] THE FREEZE GUARD covers the table's SUPPORT and RESOLUTION too:
#: a refit with a different `res_max`/`n_bins` is REFUSED rather than loaded.
PLACEMENT_FREEZE_GUARD_SUPPORT: bool = os.environ.get(
    "PLACEMENT_FREEZE_GUARD_SUPPORT", "0") != "0"

#: [M17 / O1] WHICH TABLE.  Off, the deployed `placement_frozen_params.json` is read
#: exactly as before (byte-identical defaults).  On, the refitted
#: `placement_frozen_params_m17.json` is read instead: fitted on the pooled places-mode
#: residuals with the empty-bin rule and the monotone projection ON, 36 bins of 0.05
#: tolunits over [0, 1.8), carrying its per-bin counts.  The deployed table pays
#: +0.597 nats at 5.0 tolunits and -2.237 at 1.5 -- i.e. it rewards distance.
PLACEMENT_LLR_TABLE_M17: bool = os.environ.get("PLACEMENT_LLR_TABLE_M17", "0") != "0"

#: [M17 / O2] THE CONTEXT LEVERS, re-fitted on the PLACE regime.  The frozen constants
#: (iters 5, margin 0.0, max_rivals 1, rival_tol 0.02, mutual False) were fitted on the
#: TILING-LENS regime, where similarity was graded.  Place endpoints had a BINARY
#: similarity until Mission 16, so a margin, a rival count and a mutual test meant
#: something else there.  Off, `placement_context`'s own constants are used unchanged.
PLACEMENT_CONTEXT_M17: bool = os.environ.get("PLACEMENT_CONTEXT_M17", "0") != "0"
PLACEMENT_CONTEXT_M17_ITERS: int = int(os.environ.get("PLACEMENT_CONTEXT_M17_ITERS", "5"))
PLACEMENT_CONTEXT_M17_MARGIN: float = float(
    os.environ.get("PLACEMENT_CONTEXT_M17_MARGIN", "0.0"))
PLACEMENT_CONTEXT_M17_MAX_RIVALS: int = int(
    os.environ.get("PLACEMENT_CONTEXT_M17_MAX_RIVALS", "1"))
PLACEMENT_CONTEXT_M17_RIVAL_TOL: float = float(
    os.environ.get("PLACEMENT_CONTEXT_M17_RIVAL_TOL", "0.02"))
PLACEMENT_CONTEXT_M17_MUTUAL: bool = os.environ.get(
    "PLACEMENT_CONTEXT_M17_MUTUAL", "0") != "0"

#: [M17 / O2] THE ASSIGNMENT CONTEXT.  The context iteration starts from the argmax of
#: the appearance similarity, which at 15 deg is the truth partner 17.3 % of the time;
#: a bijection (and a rotation-invariant configuration term) is not circular the way the
#: damped filter is.  Off, `context_mapping` is byte-for-byte what it was.
PLACEMENT_CONTEXT_ASSIGN: bool = os.environ.get("PLACEMENT_CONTEXT_ASSIGN", "0") != "0"
PLACEMENT_CONTEXT_ASSIGN_LAMBDA: float = float(
    os.environ.get("PLACEMENT_CONTEXT_ASSIGN_LAMBDA", "0.5"))
PLACEMENT_CONTEXT_ASSIGN_ITERS: int = int(
    os.environ.get("PLACEMENT_CONTEXT_ASSIGN_ITERS", "0"))

#: [M18 / O2] THE ROTATION CONSENSUS.  Every candidate pair implies a rotation shift from
#: the two nodes' own measured orientations; the true pairs share one shift and the
#: impostors spread.  On, the bijection is solved over the pairs that agree with the
#: modal shift first.  Off, `context_mapping` is byte-for-byte what M17 shipped.
PLACEMENT_CONTEXT_CONSENSUS: bool = os.environ.get(
    "PLACEMENT_CONTEXT_CONSENSUS", "0") != "0"
PLACEMENT_CONTEXT_CONSENSUS_TOL: float = float(
    os.environ.get("PLACEMENT_CONTEXT_CONSENSUS_TOL", "0.175"))
PLACEMENT_CONTEXT_CONSENSUS_MODES: int = int(
    os.environ.get("PLACEMENT_CONTEXT_CONSENSUS_MODES", "1"))
PLACEMENT_CONTEXT_CONSENSUS_LAMBDA: float = float(
    os.environ.get("PLACEMENT_CONTEXT_CONSENSUS_LAMBDA", "0.5"))
#: [M18 / O2] SOFT consensus: the shift nudge is added to each consistent pair's
#: similarity and NO row loses a candidate (see `consensus_mapping`).  The hard filter is
#: fragile because it is only as right as the mode; this bounds the damage a wrong mode
#: can do.  OFF (hard) by default, and the whole consensus is off by default anyway.
PLACEMENT_CONTEXT_CONSENSUS_SOFT: bool = os.environ.get(
    "PLACEMENT_CONTEXT_CONSENSUS_SOFT", "0") != "0"
PLACEMENT_CONTEXT_CONSENSUS_BONUS: float = float(
    os.environ.get("PLACEMENT_CONTEXT_CONSENSUS_BONUS", "0.15"))

#: [M18 / O1] THE M18 TABLE.  Pose-balanced mixture (equal weight over 0/5/15 deg and the
#: 1.15x scale), a 0.05-tol front to 1.0, a strictly decreasing exponential tail to 6.0,
#: PAVA + a count-scaled minimum.  0 rises, no thin bin paying positive credit, and
#: LLR(5.0) < LLR(1.5) strictly.  OFF: the deployed table stays what it was.
PLACEMENT_LLR_TABLE_M18: bool = os.environ.get(
    "PLACEMENT_LLR_TABLE_M18", "0") != "0"

#: [M20 / item 1] THE M19 DESIGN AS ONE BUNDLE.  On, the deployed matcher path applies
#: the whole Mission-19 design: the configuration-descriptor blend (K 24, w 0.25 by
#: default -- the M19 *individual* flag still defaults to 0.5, which was never the design),
#: the M18 LLR table and the M18 assignment start.  OFF: every derived switch keeps its own
#: default, so the deployed path is byte-identical to what it was before this mission.
PLACEMENT_M19: bool = os.environ.get("PLACEMENT_M19", "0") != "0"
PLACEMENT_M19_W: float = float(os.environ.get("PLACEMENT_M19_W", "0.25"))
PLACEMENT_M19_K: int = int(os.environ.get("PLACEMENT_M19_K", "24"))

#: [M19 / O1] THE NODE DESCRIPTOR.  The keypoint signature is gated by five quantised
#: slots, so many places share a key and the similarity cannot order them (measured: 43-51 %
#: of places share their full quantised key at 0 deg, and the true partner's rank-1 share is
#: 0.059 at 15 deg).  The rotation-invariant CONFIGURATION descriptor -- already computed for
#: the bijection start -- is a per-node geometry and needs no mapping.  On, it re-ranks the
#: head of every similarity row: `(1-w)*sig + w*config`.  OFF: the matrix is untouched.
PLACEMENT_NODE_DESC: bool = os.environ.get("PLACEMENT_NODE_DESC", "0") != "0"
PLACEMENT_NODE_DESC_K: int = int(os.environ.get("PLACEMENT_NODE_DESC_K", "24"))
PLACEMENT_NODE_DESC_W: float = float(os.environ.get("PLACEMENT_NODE_DESC_W", "0.5"))
#: 0 = blend EVERY positive cell of the row, which keeps one score scale: a head cell
#: whose configuration is poor is attenuated to (1-w)*s, and a tail cell that was never
#: blended would otherwise outscore it from a different scale.  A positive value truncates
#: the blend and every truncation is COUNTED (`FAILURES["desc_capped"]`) -- never silent.
PLACEMENT_NODE_DESC_MAXCELLS: int = int(
    os.environ.get("PLACEMENT_NODE_DESC_MAXCELLS", "0"))


# [MISSION 30 / A2] THE COLOUR TERM IN THE MATCHER.  The node similarity of a candidate pair is
# ``(1 - w_cfg - w_col)*sim + w_cfg*config + w_col*colour``: the shipped configuration term keeps
# its weight and colour enters BELOW it, at 0.10 (the mission's ceiling is 0.15).  OFF by default,
# so the deployed score is the two-term blend it always was.  `PLACEMENT_NODE_COLOUR_W` is the
# weight`, fixed before any read.
PLACEMENT_NODE_COLOUR: bool = os.environ.get("PLACEMENT_NODE_COLOUR", "0") != "0"
PLACEMENT_NODE_COLOUR_W: float = float(os.environ.get("PLACEMENT_NODE_COLOUR_W", "0.10"))
#: [M64 / PHASE 2R.1] THE CIELAB RING DISTANCE'S LIGHTNESS WEIGHT.  The shipped
#: colour term scored ring vectors with `np.dot` on unit-normalised (L/100, a/128,
#: b/128) rows -- the L*-swamping defect M32 fixed in `PC.d2`/`PC.similarity_lab`:
#: L is 0.4-1.0 while a, b sit near 0.05, so the unit vector's direction is almost
#: entirely lightness and every pair's cosine pins at >= 0.998.  With
#: PLACEMENT_NODE_COLOUR ON, the matcher now stores RAW `PC.features` and scores
#: with `PC.similarity_lab`.  lam_L = 0.0 is PURE CHROMINANCE (lightness excluded
#: entirely); lam_L = PC.LAMBDA_L (0.25) is the M32 default.  Default 0.0.
PLACEMENT_NODE_COLOUR_LAM_L: float = float(os.environ.get("PLACEMENT_NODE_COLOUR_LAM_L", "0.0"))
#: [M64 / PHASE 2R.1] THE KERNEL SIGMA for `PC.similarity_lab`, a DETERMINISTIC
#: label-free constant: the median pairwise `d2` distance over the pooled ring
#: vectors of the 16 reserved reference_objects (ETH-80), computed by
#: `work/tools/m64_phase2r_colour_sigma.py` (sigma = 0.31561305491994285, 8361
#: pool places).  NOT fitted on DEV/CONFIRM.  See
#: Topology/m64_phase2r_colour_sigma.json for the provenance.
PLACEMENT_NODE_COLOUR_SIGMA: float = float(os.environ.get("PLACEMENT_NODE_COLOUR_SIGMA", "0.31561305491994285"))
#: [M19 / O2] THE ADAPTIVE CAP.  A dense row (grass: median 586 places) is unreachable at a
#: fixed cap of 24.  On, each row's cap is `clamp(round(k * row_size), base, cap_max)`.
PLACEMENT_CAP_ADAPTIVE: bool = os.environ.get("PLACEMENT_CAP_ADAPTIVE", "0") != "0"
PLACEMENT_CAP_ADAPTIVE_K: float = float(os.environ.get("PLACEMENT_CAP_ADAPTIVE_K", "0.125"))
PLACEMENT_CAP_ADAPTIVE_MAX: int = int(os.environ.get("PLACEMENT_CAP_ADAPTIVE_MAX", "64"))

#: [M19 / O2] THE DEDUPLICATED CAP.  A dense row spends most of its cap on copies: at
#: 15 deg 31-49 % of places share their full quantised key and a row of 315 has 136 distinct
#: keys.  On, each row keeps the BEST candidate of each distinct key before it fills the
#: rest in similarity order, so a fixed cap buys diversity instead of duplicates.  OFF: the
#: rows are exactly `top_candidates`.
PLACEMENT_CAP_DEDUP: bool = os.environ.get("PLACEMENT_CAP_DEDUP", "0") != "0"

#: [M18 / O3] THE CANDIDATE CAP.  At 15 deg the true partner's median rank in the
#: similarity row is 11 and 69.6 % of truth pairs are OUTSIDE the deployed cap of 6, so
#: no context and no geometry term can reach them: the loss is in candidate generation,
#: not in the blend.  0 keeps the frozen `cand_cap`.
PLACEMENT_CAND_CAP: int = int(os.environ.get("PLACEMENT_CAND_CAP", "0"))

#: [M20 / item 3] THE STAGE-1 PREFILTER, when it exists.  OFF: nothing changes, and no code
#: path reads this flag -- the M20 harness computes the cheap image score and reports its
#: recall, and the deployed wiring is a later mission's decision.  Kept here so the switch
#: a read is run under appears in the manifest instead of in a notebook.
PLACEMENT_PREFILTER: bool = os.environ.get("PLACEMENT_PREFILTER", "0") != "0"

#: [M21 / O6] WHICH SHAPE OF THE CONFIGURATION DESCRIPTOR the matcher and the assignment use:
#: "sorted" (the Mission-17/19 descriptor, default and byte-identical), "rank", "angles" or
#: "ratio".  Declared here BEFORE any graph is built under it, and read by
#: `placement_context.descriptor_variant()`.
PLACEMENT_NODE_DESC_VARIANT: str = os.environ.get("PLACEMENT_NODE_DESC_VARIANT", "sorted")

#: [M21 / O1] THE FROZEN-RULER STAGE 1.  When on, the shortlist scores every pair with the
#: standardization frozen in `matching/placement_prefilter_params.json` -- one ruler for every
#: gallery item, no per-reference feature selection, no padding -- instead of the Mission-20
#: per-reference convention.  OFF by default: with it off the shortlist is byte-identical to
#: M20's.  Declared here before any shortlist is built under it.
PLACEMENT_PREFILTER_V2: bool = os.environ.get("PLACEMENT_PREFILTER_V2", "0") != "0"

#: [M21 / O3] the seed of the deterministic subsampling in the equal-coverage control.  Stated
#: here, not chosen at call time, so a re-run draws the same subsamples and the draws can be
#: repeated as a spread rather than as fresh luck.
PLACEMENT_M21_COVERAGE_SEED: int = int(os.environ.get("PLACEMENT_M21_COVERAGE_SEED", "20261118"))

#: [M21 / O3] how many draws of the equal-coverage subsample are reported as a spread.
PLACEMENT_M21_COVERAGE_DRAWS: int = int(os.environ.get("PLACEMENT_M21_COVERAGE_DRAWS", "5"))

#: [M22] THE ASSEMBLED SYSTEM (front door -> matcher rerank) and its parts.  All OFF/side-effect
#: free by default: with these off nothing in the tree calls the front door, the assembler or
#: the class score, and every deployed number is unchanged.
#:   PLACEMENT_FRONTDOOR   which front door the harness may build a shortlist with:
#:                         "off" | "appearance" | "voting" | "fused"
#:   PLACEMENT_ASSEMBLED   on = the matcher re-orders the front door's shortlist
#:   PLACEMENT_CLASS_SCORE on = a class is scored by pooling its instances' matcher scores
PLACEMENT_FRONTDOOR: str = os.environ.get("PLACEMENT_FRONTDOOR", "off")
PLACEMENT_ASSEMBLED: bool = os.environ.get("PLACEMENT_ASSEMBLED", "0") != "0"
PLACEMENT_CLASS_SCORE: bool = os.environ.get("PLACEMENT_CLASS_SCORE", "0") != "0"

#: [M22] the voting front door's parameters, fixed before any measurement:
#:   VOTE_HITS  how many nearest pool places one query place may vote with
#:   VOTE_ROT   whether a place that carries a frame also votes on the rotation (off = the
#:              3-D vote only; the ablation arm of (A))
PLACEMENT_VOTE_HITS: int = int(os.environ.get("PLACEMENT_VOTE_HITS", "3"))
PLACEMENT_VOTE_ROT: bool = os.environ.get("PLACEMENT_VOTE_ROT", "1") != "0"
#: [M22] how many pool places one query place may count in the COUNTED door (the shipped one).
#: 8 sits in the middle of a plateau that is flat from 2 to 32 on FIT (0.875-0.925 recall@8):
#: it is a design value, not a tuned one, and the report prints the whole grid.
PLACEMENT_COUNT_HITS: int = int(os.environ.get("PLACEMENT_COUNT_HITS", "8"))

# --- the bundle's DERIVED switches -------------------------------------------------------
# Written as derived values, not as a second source of truth: `m15_manifest.effective_flags`
# reads these module attributes, so with the bundle on the manifest cannot say "descriptor
# off" while the matcher is blending one.  With the bundle off nothing below runs.
#
# THE CAP IS PART OF THE DESIGN, NOT A HARNESS KNOB.  Mission 19's record was measured at
# `PLACEMENT_CAND_CAP = 24` ("plain cap 24 + descriptor"); re-running this port at the
# frozen cap of 6 reproduced the M19 cap-6 row exactly (0.509 against 0.569), which is how
# the cap, not the descriptor, was identified as the whole difference.  So the bundle sets
# it, and `placement_matcher.rescore_matrix` reads `cand_cap()` -- identical to the frozen
# value while this flag is 0, which is what keeps the defaults byte-identical.
if PLACEMENT_M19:
    PLACEMENT_NODE_DESC = True
    PLACEMENT_NODE_DESC_K = PLACEMENT_M19_K
    PLACEMENT_NODE_DESC_W = PLACEMENT_M19_W
    PLACEMENT_NODE_DESC_MAXCELLS = 0
    PLACEMENT_LLR_TABLE_M18 = True
    PLACEMENT_CONTEXT_ASSIGN = True
    PLACEMENT_CAND_CAP = int(os.environ.get("PLACEMENT_M19_CAP", "24"))

#: [M18 / O1] WHICH TABLE FILE.  Empty keeps the selector (`PLACEMENT_LLR_TABLE_M17`).
#: A path makes an arbitrary candidate bundle readable, which is how the mission's table
#: variants are A/B'd without editing a tracked file.
PLACEMENT_LLR_TABLE_PATH: str = os.environ.get("PLACEMENT_LLR_TABLE_PATH", "")

#: [M17 / O5] THE SIGNATURE PAYLOAD IS PART OF WHAT AN ARM NEEDS.  The population vector
#: rides in the signature payload and not in the graph cache key, so a graph built with
#: `KP_GRADED_POPULATION` off cannot serve the population arm.  Off, such a read is
#: COUNTED (`core/types.POPULATION_PAYLOAD_MISSES`) and falls back to the kernel; on, it
#: RAISES.  Strict is the deployment gate; tolerant is never silent.
KP_POPULATION_PAYLOAD_STRICT: bool = os.environ.get(
    "KP_POPULATION_PAYLOAD_STRICT", "0") != "0"

# ---------------------------------------------------------------------------
# [M36 / AUDIT] MEASUREMENT-CORRECTNESS SWITCHES.
#
# Every switch here is OFF by default, which keeps the shipped numbers reachable
# byte for byte; ON is the audited measurement.  Each one replaces a quantity that
# was measured, found to be a constant ladder or an artefact of the wrong space,
# and is covered by a test that goes RED when the fix is reverted.
# ---------------------------------------------------------------------------

#: [M36/AUDIT-A1] BOUNDARY CIRCULARITY IN THE RADIAL SPACE.  `circularity` was
#: `m50 / m95` where both came from `_mass_at(q) = cum[searchsorted(cum, q)]` --
#: a position in the CUMULATIVE energy array, which for a filled contour window is
#: a near-uniform ramp whatever the shape.  Measured: 0.5274 / 0.5269 / 0.5269 on
#: a disc, a square and a 5:1 sliver, and identical across 17 REGION_SHAPE nodes of
#: one cell.  ON, `circularity` is the isoperimetric ratio 4*pi*A/P^2 (1.0 = circle,
#: 0.785 = square, 0.63 = 5:1 sliver), the shape quantity the slot claims to carry.
BOUNDARY_CIRCULARITY_RADIAL: bool = os.environ.get(
    "BOUNDARY_CIRCULARITY_RADIAL", "1") != "0"

#: [M36/AUDIT-A2] REGULARITY AS AN AUTOCORRELATION.  `_compute_regularity` divided
#: by the DC term and read the AC/DC ratio, so a PERFECTLY PERIODIC texture with
#: amplitude a scores 2a/(mean+2a) and never approaches 1.0 unless the amplitude
#: dwarfs the mean.  ON, regularity is the mean-subtracted normalised autocorrelation
#: (Pearson) at the peak lag, clipped to [0, 1] -- 1.0 for any exact periodicity.
RICH_REGULARITY_CORRELATION: bool = os.environ.get(
    "RICH_REGULARITY_CORRELATION", "0") != "0"

#: [M36/AUDIT-A5] TEXTURE CONTRAST IS GRADED, NOT ABSENT, ON A UNIFORM PATCH.  A
#: patch with fewer than two significant cells reported `contrast_energy = ABSENT
#: (-1e9)` and `bin = -1`, so its contrast was DISCARDED rather than scored, and a
#: uniform patch compared as "absent" even against another uniform patch.  ON, the
#: contrast of a patch with no significant cells is measured as the residual energy
#: (`std/mean`, i.e. 0.0) and lands in bin 0.
RICH_TEXTURE_ABSENT: bool = os.environ.get("RICH_TEXTURE_ABSENT", "0") != "0"

#: [M36/AUDIT-A4] ROUGHNESS ON A SCALE THAT IS THE DISTRIBUTION'S OWN.
#: `roughness` was `var(joint_p) * 100`, the variance of the (theta, sf) energy
#: distribution times a bare 100.  It has no reference, it is INVERTED (the
#: maximally rough uniform distribution scores 0.0 while one cell holding 60 % of
#: the energy already scores 0.877) and it clips: on the shipped cell 17.2 % of
#: the 256 regions sat at exactly 1.0.  ON, roughness is the normalised entropy
#: H(p)/log N in [0, 1] -- 1.0 = the energy is spread over every orientation and
#: scale, 0.0 = one cell holds it all -- which is what the slot's name says and
#: what the x100 was trying to be.
RICH_ROUGHNESS_FULL_SCALE: bool = os.environ.get(
    "RICH_ROUGHNESS_FULL_SCALE", "0") != "0"

#: [M36/AUDIT-B3] KEYPOINT ANISOTROPY AS THE TWO MEASURED AXES.  The keypoint frame emitted
#: `along = min(1.0, 0.5*(vx+vy) + 4.0)`: `vx`/`vy` are error VARIANCES >= 1e-3, so the
#: sum is >= 2e-3 and the +4.0 pins every candidate at 1.0 (0 of 2,218 measured
#: values below 1.0).  ON, `lenses/keypoints.py` emits `across, along = vx, vy` -- the two
#: measured per-axis variances themselves, one per axis.
#:
#: [M40 / item 6] The comment here used to promise `max(|vx|,|vy|) / min(|vx|,|vy|)`, a slimness
#: RATIO.  The code has never computed that: it emits the variances, not their ratio.  The flag
#: is not in the shipped path, so the DOCUMENTATION is corrected to the code rather than the
#: other way round (changing the code would move a measured quantity on no evidence).
#:
#: [M38 / F6] … AND M40's CONCLUSION DID NOT SURVIVE THE MEASUREMENT.  "Not in the shipped path"
#: was exactly the defect: with the flag OFF, `along = min(1, 0.5*(vx+vy) + 4)` is 1.0 for every
#: edge keypoint (0 of 2,218 values below 1), i.e. the shipped tree claimed a two-axis anisotropy
#: and emitted a constant.  Worse, the pair it emits with the flag ON was still saturated: `vx`
#: and `vy` are `1/(2|den|)` clipped to 1, and M31 measured ONE distinct value over 46,059 places.
#: M38 therefore ships the flag ON *and* emits `_var_of(...) = 1/(1+|den|/|c0|)` -- monotone in
#: sharpness and unsaturated -- rotated into the keypoint's own frame.  The trade is a real node
#: movement, which the owner authorised for a verified bug fix.
KP_ANISOTROPY_RATIO: bool = os.environ.get("KP_ANISOTROPY_RATIO", "1") != "0"

#: [M38 / F6] THE KEYPOINT NOISE FLOOR.  `lenses/keypoints.py` thresholds each response map at a
#: per-image PERCENTILE, which is a quota by construction: a blank frame still emits its 1.5 % /
#: 1.5 % / 3 % share of "corners", "blobs" and "edge" points.  Measured on a uniform field plus
#: additive noise: 0 detections at sigma = 0, then 98 / 91 / 101 / 103 at sigma = 0.5 / 1 / 2 / 5
#: grey levels -- detectors reporting points that are nothing but noise.  A relative floor cannot
#: repair that (`median + K*1.4826*MAD` needs K = 317 on the Harris map, because on a nearly flat
#: frame most pixels are exactly equal).  This is `K` in front of the ABSOLUTE, kernel-aware
#: noise-equivalent response: the image's own noise level (Immerkaer's estimator) pushed through
#: the filter that produces the map, times a per-kind factor for how far noise alone reaches
#: (`_KP_NOISE_TAIL`).  The threshold is the MAX of the percentile and this floor, so structured
#: content is untouched (measured on 8 ETH-80 views: identical counts at K = 0, 6 and 20) and a
#: flat frame emits nothing (residual: 1 false point per frame at sigma >= 1, 5 at sigma = 0.5,
#: where the estimator's own 8-bit quantisation bias bites).
KP_NOISE_FLOOR_K: float = float(os.environ.get("KP_NOISE_FLOOR_K", "6.0"))

#: [M38 / F8] THE INTERIOR FIELD'S ABSOLUTE EDGE FLOOR AND ITS CHROMATIC BARRIER.
#: `INTERIOR_EDGE_ABS_MIN` is the smallest gradient the data can express (half an 8-bit grey
#: level): the field's floor was purely RELATIVE (`median + 2*1.4826*MAD`), so on a plane with no
#: gradient at all it normalised the float rounding errors into a full-strength barrier (measured:
#: `edge.max() = 1.000`, 10 % of the frame above half scale, on a frame whose luminance span was
#: 1.5e-8).  `INTERIOR_CHROMA_BARRIER` makes the barrier the pixel-wise maximum of the normalised
#: luminance and opponent-plane magnitudes, so a boundary with no luminance gradient -- an
#: isoluminant red-on-green edge -- is still a wall: measured on such a disc, `edge.max()` is
#: 0.000 from luminance alone and 1.000 once chroma is read, and the disc's centre goes from an
#: enclosure of 0.000 to 1.000.  On a real ETH-80 view the barrier's mean goes 0.063 -> 0.088 and
#: the enclosure field correlates 0.849 with its luminance-only reading, so this MOVES the graph.
INTERIOR_EDGE_ABS_MIN: float = float(os.environ.get("INTERIOR_EDGE_ABS_MIN", "%.10f" % (0.5 / 255.0)))
INTERIOR_CHROMA_BARRIER: bool = os.environ.get("INTERIOR_CHROMA_BARRIER", "1") != "0"

#: [M36/AUDIT-B1] LENS AREA FROM THE OBSERVATION'S REAL SHAPE.  `RegionShapeLens`
#: and `RegionShape` (derived_common) read `getattr(observation, "image_area", 0.0)
#: or 1.0`; `Observation2D` has NO `image_area` attribute (it exposes `image_shape`),
#: so the divisor was always 1.0, `log10(area/1.0) >= 0` for every region, and the
#: area slot saturated on its top bin for 98 of 98 measured observations.  ON, the
#: area comes from `image_shape[0] * image_shape[1]`.
LENS_AREA_FROM_SHAPE: bool = os.environ.get("LENS_AREA_FROM_SHAPE", "1") != "0"

#: [M36/AUDIT-C2] ONE ANCHOR NAMESPACE PER LOOKUP.  `SurfaceLens` looked up
#: `color_by[anchor]` / `tex_by[anchor]` / `bo_by[anchor]` with the anchor of a
#: PEAK_CHAIN detection (PEAK_ANCHOR_BASE + CHAIN_ANCHOR_OFFSET + k), while those
#: three maps are keyed by region ids and by PEAK_ANCHOR_BASE + i.  The integer bands
#: are disjoint by construction (offsets 1e5 apart, a cell has < 100 peaks), so all
#: three lookups MISSED on every row; `ContourLens` looked up `bo_by_anchor[a_u]`
#: (a BorderOwnership/peak anchor) with an ORIENTATION anchor for the same reason.
#: ON, each lookup resolves through its own producer's anchor band via
#: `lenses/_anchors.py` (peak -> chain membership; region -> peak by containment),
#: and the zero-hit case is COUNTED (`lenses._anchors.ANCHOR_RESOLUTION`).
LENS_ANCHOR_RESOLUTION: bool = os.environ.get("LENS_ANCHOR_RESOLUTION", "1") != "0"

#: [M36/AUDIT-A3] THE L6 ADDRESS CARRIES ITS MEASUREMENT AND ITS EDGES.  The L6
#: vector address encoded `sigs[ni] = (kind,)`: the node's class alone, so two
#: graphs with the same node/edge types and different geometry hashed to the same
#: address (the content vector was never built), and `edges` were read out of a
#: `dict` that only exists on the binder path, so a cell's frozenset edges were
#: dropped entirely.  ON, the component is `(kind, sigma-or-1.0)` and edges are read
#: from either a dict or an iterable.
FE_L6_SIGMA_CONTENT: bool = os.environ.get("FE_L6_SIGMA_CONTENT", "0") != "0"

#: [M36/AUDIT-C1] PLACES ARE CONTENT TOKENS.  `CONTENT_TOKEN_LENSES` listed
#: Texture/Color/RegionShape/Surface/BorderOwnership/ContourFragment but NOT the
#: place layers (Blob/BoundaryArc/CornerPoint), so 518 of a cell's 1,506 nodes --
#: every place node -- could never enter an L1/L3 address.  ON, the place classes
#: are listed (their `alpha` is `u`, the same region id the region layers use).
FE_CONTENT_PLACES: bool = os.environ.get("FE_CONTENT_PLACES", "0") != "0"

#: [M36/AUDIT-A4b] DECLARED BUT NOT WIRED.  An earlier reading of the audit held
#: that `_l3_spine` chained detections of different content classes to each other;
#: the shipped `_l3_spine` does not read `d.kind` at all (it links mutual nearest
#: neighbours among the content-token positions), so there is no mixed-class gate
#: to add and this flag is deliberately inert.  Kept named so the audit's claim has
#: a visible verdict rather than a silent absence.
FE_SPINE_KIND_GATE: bool = os.environ.get("FE_SPINE_KIND_GATE", "0") != "0"

# =============================================================================
# [M64 / STAGE 3] SEGREGATED CHANNELS -- opt-in, default OFF, bit-identical when off.
# =============================================================================
#: THE CHANNEL PARTITION'S MASTER SWITCH.  OFF: every joint_mcs call is bit-identical
#: to the pre-Stage-3 code.  ON: the monolithic alignment is replaced by four
#: per-channel alignments (BOUNDARY / COLOUR / SURFACE / STRUCTURE) whose scores are
#: fused by matching.channel_fusion (null-corrected positive evidence, bound to a
#: single [0,1] pair score).  All slicing/routing lives in matching/channel_graphs.py;
#: the graph builders are untouched (A3: no coordinates are invented for folded
#: attribute nodes).
MATCH_SEGREGATED_CHANNELS: bool = os.environ.get("MATCH_SEGREGATED_CHANNELS", "0") != "0"
#: The channel-local spatial k-NN: k = 12 nearest GENUINELY ANCHORED nodes of the same
#: channel within 4*sigma (sigma = the graph's median NN spacing over its anchored nodes).
#: Edges are carried as SOURCE_FRAME_PLACEMENT with the vector in the source node's own
#: frame (the tree's own comparison path), undirected union-of-both-directions.
MATCH_CHANNEL_KNN_K: int = int(os.environ.get("MATCH_CHANNEL_KNN_K", "12"))
MATCH_CHANNEL_KNN_RADIUS_SCALES: float = float(
    os.environ.get("MATCH_CHANNEL_KNN_RADIUS_SCALES", "4.0"))
#: DENSE_FIELD ablation inside SURFACE: ON (default) = shipped partition (DENSE_FIELD is a
#: SURFACE member); OFF = DENSE_FIELD nodes drop out of the channel partition altogether
#: (a SURFACE ablation measured against SURFACE; the channel itself is NEVER a 5th channel).
MATCH_CHANNEL_DENSE_FIELD: bool = os.environ.get("MATCH_CHANNEL_DENSE_FIELD", "1") != "0"
#: An anchored COLOUR node is coloured in the chromatic (a*, b*) plane: the COLOUR channel's
#: node similarity uses the raw CIELAB ring content read through `PC.similarity_lab` at the
#: label-free sigma (`PLACEMENT_NODE_COLOUR_SIGMA`, 0.31561305491994285) with
#: `PLACEMENT_NODE_COLOUR_LAM_L` = 0.0 (pure chrominance), replacing the class kernel's
#: lightness-dominated signature for those nodes.  OFF (default): COLOUR is scored by the
#: registered signature kernel like every other channel.
MATCH_CHANNEL_COLOUR_LAB: bool = os.environ.get("MATCH_CHANNEL_COLOUR_LAB", "0") != "0"
#: The cross-channel BINDING edges (CrossChannelBridge: BORDER_OWNERSHIP_EDGE,
#: TEXTURE_BOUNDARY_EDGE, cross-channel SOURCE_FRAME_PLACEMENT, CURVE_CONTAINMENT /
#: PART_CONTAINMENT, SURFACE_GROUPING -- the edges that cross the channel partition).  They
#: are never scored inside a channel; the bridge measures them kappa in [0,1] (how much of
#: the induced cross-channel structure a mapped pair preserves) and pair_score applies
#: (1 - eta) + eta * kappa.  ON = eta_bind is read from MATCH_CHANNEL_BINDING_WEIGHT;
#: OFF (default) = eta_bind 0.0, the bridge is computed for the record only.
MATCH_CHANNEL_BINDING: bool = os.environ.get("MATCH_CHANNEL_BINDING", "0") != "0"
#: eta_bind, in [0,1]: how much of the pair score the cross-channel binding factor carries.
#: 0.0 (default) = the intrinsic fused score alone.
MATCH_CHANNEL_BINDING_WEIGHT: float = float(
    os.environ.get("MATCH_CHANNEL_BINDING_WEIGHT", "0.0"))
#: The query-cohort contrast tie-breaker: after per-candidate pair_score, ONE weight vector
#: is computed over the query's whole candidate cohort (channel_fusion.cohort_score) and
#: every candidate is re-fused under it.  OFF (default): pair_score's own priors only.
MATCH_COHORT_CONTRAST: bool = os.environ.get("MATCH_COHORT_CONTRAST", "0") != "0"
#: The per-channel prior weights (mean-1 normalised inside pair_score).  Read as a mapping
#: by channel_graphs.channel_priors(); all four equal until a read says otherwise.
MATCH_CHANNEL_WEIGHTS: str = os.environ.get("MATCH_CHANNEL_WEIGHTS", "1,1,1,1")
#: The channel fusion constants, declared here so the digest moves with them (channel_fusion's
#: own DEFAULT_* are the same values; pair_score is CALLED with these).
MATCH_CHANNEL_FUSION_BETA: float = float(os.environ.get("MATCH_CHANNEL_FUSION_BETA", "0.55"))
MATCH_CHANNEL_FUSION_LAMBDA: float = float(os.environ.get("MATCH_CHANNEL_FUSION_LAMBDA", "0.60"))
MATCH_CHANNEL_FUSION_P: float = float(os.environ.get("MATCH_CHANNEL_FUSION_P", "3.0"))
MATCH_CHANNEL_GAMMA: float = float(os.environ.get("MATCH_CHANNEL_GAMMA", "0.0"))
MATCH_CHANNEL_NEG_DELTA: float = float(os.environ.get("MATCH_CHANNEL_NEG_DELTA", "0.08"))
#: The per-channel aligner budget: a channel is a SMALLER graph than the monolith, so the
#: budget the monolith spends on the whole graph is divided by the number of non-empty
#: channels on the pair (never below MATCH_CHANNEL_MIN_PAIR_EVALS).  0 = no division
#: (each channel gets the full MATCH_ALIGN_MAX_PAIR_EVALS, the conservative default until
#: the pilot measures a division's effect).
MATCH_CHANNEL_BUDGET_DIVIDE: bool = os.environ.get("MATCH_CHANNEL_BUDGET_DIVIDE", "0") != "0"
MATCH_CHANNEL_MIN_PAIR_EVALS: int = int(os.environ.get("MATCH_CHANNEL_MIN_PAIR_EVALS", "10000"))
#: The multi-view wrapper: score every stored view of a gallery object through the SAME
#: pair_score and take the best view (v*(G) = argmax_v); the cohort contrast runs ONCE at
#: object level over {(G_i, v*(G_i))}.  Never pool max_v inside a channel before fusion.
MATCH_MULTIVIEW: bool = os.environ.get("MATCH_MULTIVIEW", "0") != "0"

# =====================================================================================
# [M65 / STAGE 5] STEP 1 -- LABEL-FREE PER-PAIR CHANNEL RELIABILITY + COHORT GATE
# =====================================================================================
# `fused_pair_score` keeps reliability = 1.0 for every PRESENT channel, so a degraded or
# foreshortened stream (low above-null evidence) outvotes a clean one with equal 1,1,1,1
# weight.  On the Stage 4 DEV artifact a label-free execution/sharpness reliability --
#   r_c = max(floor, positive_evidence(s_c, mu_c) ** alpha)
# -- measured analytically on the SAVED Stage 4 DEV 192 + MV DEV 64x4 rows (zero aligner
# replay, zero null change): DEV 3-bin AUC 0.8958 -> 0.9028, top-1 0.7708 -> 0.7917;
# MV best-of-4 AUC 0.9375 (same), top-1 0.8750 -> 0.9375.  It reads ONLY the channel's own
# score against its calibrated null and falls back to a fixed floor: no labels, no fitted
# weights, no per-view constants.
#
# DEFAULT OFF.  With the flag off `fused_pair_score` computes the shipped reliability exactly
# (present -> 1.0) and every Stage 4 score is bit-identical.
MATCH_S5_CHANNEL_RELIABILITY: bool = os.environ.get("MATCH_S5_CHANNEL_RELIABILITY", "0") != "0"
#: Exponent on the channel's positive evidence (0.5 = square root; one fitted-free value
#: pre-registered from the analytic read above).
MATCH_S5_CHANNEL_RELIABILITY_ALPHA: float = float(
    os.environ.get("MATCH_S5_CHANNEL_RELIABILITY_ALPHA", "0.5"))
#: Floor of the reliability factor, so a present-but-weak channel keeps r_c > 0 and stays
#: in the fused denominators (the module's reliability semantics: 0 is only for ABSENT).
MATCH_S5_CHANNEL_RELIABILITY_FLOOR: float = float(
    os.environ.get("MATCH_S5_CHANNEL_RELIABILITY_FLOOR", "0.05"))

#: The COHORT gate (`channel_fusion.cohort_weights`): the Stage 4 defaults (0.25 / 0.20) shut
#: off 35/48 DEV groups because the median group max utility is 0.2012.  On the DEV utility
#: distribution only (pre-registered from the analytic read, not fitted on CONFIRM): 0.10 / 0.05
#: shuts 2/48 DEV groups and measured DEV 3-bin AUC 0.8958 -> 0.9028, top-1 0.7708 -> 0.7917,
#: MV unchanged.  Defaults equal the Stage 4 values, so OFF is bit-identical.
MATCH_COHORT_SIGNAL_GATE: float = float(
    os.environ.get("MATCH_COHORT_SIGNAL_GATE", "0.25"))
MATCH_COHORT_SHRINK_FLOOR: float = float(
    os.environ.get("MATCH_COHORT_SHRINK_FLOOR", "0.20"))

# =====================================================================================
# [M65 / STAGE 5] STEP 3 -- THE SWAP-PASS BUDGET SHARE (SURFACE/BOUNDARY COLD-START FIX)
# =====================================================================================
# `alignment._swap_pass` runs its coupled-swap sweeps BEFORE the next assignment
# refinement round.  On the SURFACE and BOUNDARY channels its candidate list is 10-30x
# the pair budget (probe pair: 11,175 swap candidates vs 200,000 evals), so sweep 0 of
# round 1 consumes the WHOLE `MATCH_ALIGN_MAX_PAIR_EVALS` budget: the assignment
# refinement (rounds 2..N) never runs and the alignment returns a 1-round mapping with
# `budget_exhausted=True`.  Measured on the probe pair (apple/2 066-063 vs 066-117,
# Stage 4 config, forward direction):
#   SURFACE  0.373718 (1 round, exhausted, 9.2 s) -> 0.375343 (3 rounds, converged, 5.3 s)
#   BOUNDARY 0.377754 (1 round, exhausted, 30.0 s) -> 0.377635 (3 rounds, converged, 5.1 s)
#   COLOUR   0.474028 -> 0.476561;  STRUCTURE 0.458482 -> 0.456533
# and on the 4-candidate apple/2 group the truth-minus-best-impostor gap on SURFACE moves
# 0.1095 -> 0.1107 at 0.10.  The swap pass may spend at most `share` of the pair budget
# across the WHOLE alignment (the rest is reserved for the assignment refinement).
# A share of 0.0 (the default) is OFF = the shipped unlimited swap pass and every Stage 4
# score is bit-identical.
MATCH_S5_SWAP_BUDGET_SHARE: float = float(
    os.environ.get("MATCH_S5_SWAP_BUDGET_SHARE", "0.0"))

# M66 / Stage 6 controls. Dedicated swap accounting is independent of the frozen S5
# cumulative-pair-evaluation cap. All controls remain inert unless explicitly enabled.
MATCH_S6_SWAP_COUNTER: bool = os.environ.get("MATCH_S6_SWAP_COUNTER", "0").strip().lower() in (
    "1", "true", "yes", "on")
MATCH_S6_SWAP_BUDGET_SHARE: float = float(
    os.environ.get("MATCH_S6_SWAP_BUDGET_SHARE", "0.0"))
MATCH_S6_FEATURE_EVIDENCE: bool = os.environ.get("MATCH_S6_FEATURE_EVIDENCE", "0").strip().lower() in (
    "1", "true", "yes", "on")
MATCH_S6_FEATURE_PROFILE: str = os.environ.get("MATCH_S6_FEATURE_PROFILE", "")
MATCH_S6_COHORT_LIVE: bool = os.environ.get("MATCH_S6_COHORT_LIVE", "0").strip().lower() in (
    "1", "true", "yes", "on")
MATCH_S6_COHORT_RAW_EVIDENCE: bool = os.environ.get("MATCH_S6_COHORT_RAW_EVIDENCE", "0").strip().lower() in (
    "1", "true", "yes", "on")
MATCH_S6_PRUNE: bool = os.environ.get("MATCH_S6_PRUNE", "0").strip().lower() in (
    "1", "true", "yes", "on")
#: [M66 / 2.3] coarse-to-fine VIEW pruning: under MATCH_S6_PRUNE the multi-view path
#: scores only the top MATCH_S6_PRUNE_VIEWS stored views ranked by a cheap colour-
#: histogram cue computed from the already-loaded images (no graph work).  The
#: declared DEV-only selection grid is {1, 2, 3} against the full 4; the default 2
#: is written down before the S6 DEV sweep, never tuned on conf16.
MATCH_S6_PRUNE_VIEWS: int = int(os.environ.get("MATCH_S6_PRUNE_VIEWS", "2"))

# M70 controls. The master switch gates the whole shared-Place architecture (one shared
# Place map, one shared Place-to-Place correspondence, four separable per-channel
# readout/continuity geometries over the same Place IDs). Default OFF: with it False no
# M70 code path may run, Stage 4/5 behaviour stays bit-identical (alloff golden 0/96),
# and the name auto-folds into `m58_calibrate_null.flag_digest()` (MATCH_* prefix) so
# every cached artifact stamped with that digest goes stale the moment it flips.
MATCH_M70_ENABLED: bool = os.environ.get("MATCH_M70_ENABLED", "0").strip().lower() in (
    "1", "true", "yes", "on")
