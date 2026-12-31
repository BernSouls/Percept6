# CONTEXT BUNDLE — 00_contracts

HEAD: 7e2516d780f799fb9f49e3e55c6e70dfb16d95a7  (commit date 2026-12-31)

## Owned files (primary ownership)

- `contracts/__init__.py` (0 lines)
- `contracts/_text.py` (804 lines)
- `contracts/concept_graph.py` (269 lines)
- `contracts/contracts.py` (899 lines)
- `contracts/digests.py` (27 lines)
- `contracts/geometry_ops.py` (44 lines)
- `contracts/graded_features.py` (90 lines)
- `contracts/graph_keys.py` (174 lines)
- `contracts/graph_types.py` (168 lines)
- `contracts/hashing.py` (181 lines)
- `contracts/junction_families.py` (2 lines)
- `contracts/keypoint_classes.py` (262 lines)
- `contracts/m70_digests.py` (50 lines)
- `contracts/place_key.py` (127 lines)
- `contracts/population.py` (508 lines)
- `contracts/population_distance.py` (503 lines)
- `contracts/quantize.py` (138 lines)
- `contracts/registries.py` (2174 lines)
- `contracts/schema.py` (2346 lines)
- `contracts/slots.py` (363 lines)
- `contracts/spatial.py` (107 lines)
- `contracts/types.py` (903 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:contracts/__init__.py`
- block 3: `owned:contracts/_text.py`
- block 4: `owned:contracts/concept_graph.py`
- block 5: `owned:contracts/contracts.py`
- block 6: `owned:contracts/digests.py`
- block 7: `owned:contracts/geometry_ops.py`
- block 8: `owned:contracts/graded_features.py`
- block 9: `owned:contracts/graph_keys.py`
- block 10: `owned:contracts/graph_types.py`
- block 11: `owned:contracts/hashing.py`
- block 12: `owned:contracts/junction_families.py`
- block 13: `owned:contracts/keypoint_classes.py`
- block 14: `owned:contracts/m70_digests.py`
- block 15: `owned:contracts/place_key.py`
- block 16: `owned:contracts/population.py`
- block 17: `owned:contracts/population_distance.py`
- block 18: `owned:contracts/quantize.py`
- block 19: `owned:contracts/registries.py`
- block 20: `owned:contracts/schema.py`
- block 21: `owned:contracts/slots.py`
- block 22: `owned:contracts/spatial.py`
- block 23: `owned:contracts/types.py`
- block 24: `ext:fixed_features/cache.py:ROOT`
- block 25: `ext:fixed_features/cache.py:frontend_source_digest`
- block 26: `ext:fixed_features/recipe.py:ensure_recipe`
- block 27: `caller:orchestrator/runner.py:1`
- block 28: `caller:orchestrator/runner.py:20`
- block 29: `caller:orchestrator/runner.py:77`
- block 30: `caller:scripts/inspect_channels.py:28`
- block 31: `caller:scripts/inspect_channels.py:105`
- block 32: `caller:scripts/inspect_channels.py:154`
- block 33: `caller:scripts/make_xray_z8b.py:293`
- block 34: `caller:scripts/make_xray_z8b.py:337`
- block 35: `caller:scripts/pc_eval_build_f.py:1`
- block 36: `caller:scripts/pc_eval_build_f.py:35`
- block 37: `caller:scripts/pc_eval_build_f.py:163`
- block 38: `caller:scripts/pc_eval_build_h.py:32`
- block 39: `caller:scripts/pc_eval_build_h.py:180`
- block 40: `caller:scripts/pc_eval_build_h.py:219`
- block 41: `caller:attention_memory/attention_wiring.py:5`
- block 42: `caller:attention_memory/attention_wiring.py:53`
- block 43: `caller:attention_memory/attention_wiring.py:98`
- block 44: `caller:channels_placemap/continuity.py:1`
- block 45: `caller:channels_placemap/continuity.py:20`
- block 46: `caller:channels_placemap/continuity.py:144`
- block 47: `caller:channels_placemap/placemap.py:1`
- block 48: `caller:channels_placemap/placemap.py:16`
- block 49: `caller:channels_placemap/placemap.py:51`
- block 50: `caller:channels_placemap/placemap_frame.py:3`
- block 51: `caller:channels_placemap/placemap_frame.py:149`
- block 52: `caller:channels_placemap/placemap_frame.py:384`
- block 53: `caller:channels_placemap/placemap_readouts.py:2`
- block 54: `caller:channels_placemap/placemap_readouts.py:143`
- block 55: `caller:channels_placemap/placemap_readouts.py:175`
- block 56: `caller:channels_placemap/placemap_v2_precompute.py:3`
- block 57: `caller:channels_placemap/placemap_v2_precompute.py:34`
- block 58: `caller:channels_placemap/placemap_v2_precompute.py:66`
- block 59: `caller:consensus/consensus.py:257`
- block 60: `caller:contours_ownership/chain_formation.py:542`
- block 61: `caller:contours_ownership/chain_formation.py:580`
- block 62: `caller:contours_ownership/chain_formation.py:693`
- block 63: `caller:contours_ownership/chain_polylines.py:28`
- block 64: `caller:contours_ownership/chain_polylines.py:176`
- block 65: `caller:contours_ownership/chain_polylines.py:489`
- block 66: `caller:contours_ownership/contour_field.py:8`
- block 67: `caller:contours_ownership/contour_field.py:39`
- block 68: `caller:contours_ownership/contour_field.py:68`
- block 69: `caller:contours_ownership/contour_peak.py:1`
- block 70: `caller:contours_ownership/contour_peak.py:27`
- block 71: `caller:contours_ownership/contour_peak.py:57`
- block 72: `caller:contours_ownership/contour_structure.py:4`
- block 73: `caller:contours_ownership/contour_structure.py:175`
- block 74: `caller:contours_ownership/contour_structure.py:204`
- block 75: `caller:contours_ownership/depth.py:1`
- block 76: `caller:contours_ownership/depth.py:49`
- block 77: `caller:contours_ownership/depth.py:103`
- block 78: `caller:contours_ownership/fragment_ownership.py:54`
- block 79: `caller:contours_ownership/fragment_ownership.py:86`
- block 80: `caller:contours_ownership/fragment_ownership.py:143`
- block 81: `caller:diagnostics_eval/evaluation.py:13`
- block 82: `caller:diagnostics_eval/evaluation.py:167`
- block 83: `caller:diagnostics_eval/evaluation.py:213`
- block 84: `caller:enclosure/interior_field.py:1`
- block 85: `caller:enclosure/interior_field.py:44`
- block 86: `caller:enclosure/interior_field.py:75`
- block 87: `caller:fixed_features/_anchors.py:1`
- block 88: `caller:fixed_features/_anchors.py:33`
- block 89: `caller:fixed_features/base.py:1`
- block 90: `caller:fixed_features/base.py:41`
- block 91: `caller:fixed_features/base.py:90`
- block 92: `caller:fixed_features/build.py:14`
- block 93: `caller:fixed_features/build.py:102`
- block 94: `caller:fixed_features/build.py:141`
- block 95: `caller:fixed_features/cache.py:1`
- block 96: `caller:fixed_features/cache.py:29`
- block 97: `__PINS__`

### `contracts/__init__.py:1-0`

```python

```

### `contracts/_text.py:1-804`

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

#: [Commit G] single source for the chain-polyline minimum (was 8
#: here vs a live local 3 in contours_ownership.chain_polylines;
#: the _text value had no readers). 3 is the minimum carrying a
#: non-degenerate turn angle at the middle vertex.
CHAIN_MIN_POLYLINE = 3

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

### `contracts/concept_graph.py:1-269`

```python
"""Pattern nodes and typed edges recorded by the image graph writer."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from typing import Any

import contracts._text as P
from contracts.population import merge_populations
from contracts.registries import SELF_BINDER_TYPES, get_population_axes
from contracts.schema import EdgeParams, EdgeParamsMixture
from contracts.types import EdgeType, TypedSignature


class ConceptFamily(Enum):
    """Family labels used by Binder's subgraph classifier."""

    SPATIAL_OBJECT = auto()
    EVENT_CAUSAL = auto()
    TEMPORAL_CHAIN = auto()
    RECURSIVE_COMPOSITION = auto()
    CROSS_DOMAIN_PATTERN = auto()

@dataclass
class Edge:
    """Typed relation with a pending observation and a committed weight."""

    parent: int
    child: int
    weight: float
    edge_type: EdgeType
    inactive_time: int = 0
    pending_signal: float = 0.0
    observed_at: int = -1
    initialized: bool = False
    params: EdgeParams | EdgeParamsMixture | None = field(default=None, compare=False)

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

### `contracts/contracts.py:1-899`

```python
"""[M70] Typed immutable contracts: Place, PlaceReadouts, GeometryEdge,
ChannelGeometry, SharedAlignment, Evidence.

Every type is a frozen dataclass with tuple-coerced, finite-float fields, a
``schema`` version string, JSON-safe ``to_dict()`` / ``from_dict()`` round-trips
(typed: wrong/missing schema refuses), and the Directed Frame Rule baked into
construction: every angle is normalized to canonical ``[0, 2*pi)`` at build time,
so a frame bearing can never silently become an undirected mod-pi axis.

Storage contract (Item 2 reads these fields, never pixel-grid internals):
  * ``Place.anchor`` / ``Place.centroid`` are pixels of the view image and come
    strictly from the graph and dense-field measurements (never masks);
  * ``Place.r_norm`` (r/extent) and ``Place.theta`` are the scale-normalized
    object-centered polar coordinates in the Place's DIRECTED frame;
  * ``Place.curvature_norm`` is the scale-normalized curvature of the supporting
    contour/ridge at the anchor;
  * readouts are four separable slots per Place (``PlaceReadouts``), one per
    channel, with no cross-channel mixing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Tuple

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")  # was matching/m70/__init__

TWO_PI = 2.0 * math.pi

#: Schema keys -- bump the suffix on any field change; ``from_dict`` refuses others.
SCHEMA_PLACE = "m70-place-v3"        #: [v2.1] signed isophote curvature_norm
SCHEMA_READOUTS = "m70-readouts-v7"   #: [1D.5a] COLOUR edge-sided slot 60 (was v6 58/60/33/29; v5 39/57/33/7)
SCHEMA_EDGE = "m70-geometry-edge-v2"   #: [M3] scale_ratio field removed
SCHEMA_GEOMETRY = "m70-channel-geometry-v4"  #: [v2.2] channel-distinct selection
SCHEMA_ALIGNMENT = "m70-shared-alignment-v1"
SCHEMA_EVIDENCE = "m70-evidence-v1"
SCHEMA_PLACEMAP = "m70-place-map-v6"   #: [1D.5a] COLOUR dim 60->61
COLOUR_CONSTANCY_MODES = ("none", "grey_world", "retinex", "border_illuminant")

#: [v2.1] Fixed-mode agreement kernel selectable in every entry point.
#: ``per_dim`` (DEFAULT): mean_d exp(-dz_d^2 / T_ch) -- one outlier
#: dimension can no longer collapse the whole channel to 0; identical to
#: variable_similarity's kernel.  ``legacy``: exp(-mean_d dz_d^2 / T_ch) --
#: kept only for ablation / old-number comparison.
KERNEL_MODES: Tuple[str, ...] = ("per_dim", "legacy")
KERNEL_MODE: str = "per_dim"

#: [AUDIT 2/3] The canonical readout layout: 3 polar rings x 8 sectors = 24
#: sector cells per channel vector.  READOUT_DIMS lives here (the contract,
#: not the builder): BOUNDARY 24 + corner/junction/border-own/curvature +
#: T-junction occlusion / 3D-vertex (Y/L/ARROW) presence + contour
#: termination presence + 8 axial oriented-energy bins; COLOUR 48
#: (a*, b*) pairs + 3 circular chroma (cos 2theta, sin 2theta, coh) +
#: anchor (L, a*, b*) + 3 coarse low-frequency dims (L* mean, L*
#: contrast, coarse chroma mean); SURFACE 24 + roughness/isotropy/mean
#: activity/mean coh/cos2phi/sin2phi + 3 smooth-shading gradient dims;
#: STRUCTURE (radius, axial canonical cos/sin, local landmark density,
#: elongation, directional dispersion, radial alignment) = 7.
#: [Part 4 extended representations] append-only modules (old slots
#: bit-identical): BOUNDARY 39->58 (chroma-only axial hist8 +
#: log(E_chroma/E_lum) + weighted isophote-curvature moments +
#: orientation entropy + 2nd-harmonic tensor energy + signed normal
#: polarity + normal-profile phase: detrended lag-1 autocorrelation
#: and Gabor energies at lambda=4/8px); COLOUR 57->61 (inner-outer
#: ΔL*, inner-outer Δchroma, chroma_share = dAB/(dL+dAB), and
#: [1D.5a] edge-sided oriented Lab contrast across the dominant
#: gradient normal at slot 60);
#: STRUCTURE 7->29 (contour-tangent orientation hist 3 rings x 4
#: axial bins + chromatic contour hists for opponents o1/o2 (4+4) +
#: annulus valid-pixel fraction + annulus gradient energy).
#: Ablation gate for FIT splits: list any appended slot in
#: FEATURE_META_DIMS_V1 to exclude it from every channel distance
#: without touching readout construction.
READOUT_DIMS_V1: Dict[str, int] = {
    "BOUNDARY": 58, "COLOUR": 61, "SURFACE": 33, "STRUCTURE": 29,
}
#: [Part 3] the compact v2 descriptor (READOUT_DIMS_V2 etc.) is DELETED:
#: superseded by the atoms v3 basis for learned scoring and by this v1
#: contract for m70 place readouts.  ``descriptor_version`` plumbing is
#: kept (public API) but only "v1" is valid.
DESCRIPTOR_VERSIONS: Tuple[str, ...] = ("v1",)
DEFAULT_DESCRIPTOR_VERSION: str = "v1"
_DESCRIPTOR_DIMS: Dict[str, Dict[str, int]] = {
    "v1": READOUT_DIMS_V1,
}
READOUT_DIMS: Dict[str, int] = READOUT_DIMS_V1


def readout_dims_for(version: str = DEFAULT_DESCRIPTOR_VERSION) -> Dict[str, int]:
    """Readout dimensions for a descriptor version (fail loud on unknown)."""
    if version not in _DESCRIPTOR_DIMS:
        raise ValueError("unknown descriptor_version %r" % (version,))
    return dict(_DESCRIPTOR_DIMS[version])


def descriptor_version_for_dims(dims: Mapping[str, int]) -> str:
    """Recover the descriptor version from an exact four-channel dim map."""
    got = {ch: int(dims.get(ch, -1)) for ch in CHANNELS}
    for version, ref in _DESCRIPTOR_DIMS.items():
        if got == ref:
            return version
    raise ValueError("readout dims do not match any descriptor version: %r"
                     % (got,))


def descriptor_version_of_readouts(readouts) -> str:
    """Recover descriptor version from PlaceReadouts (never guesses)."""
    seq = tuple(readouts)
    if not seq:
        raise ValueError("cannot infer descriptor version from empty readouts")
    dims = {ch: len(getattr(seq[0], ch.lower())) for ch in CHANNELS}
    return descriptor_version_for_dims(dims)


def descriptor_version_of_map(pm) -> str:
    """Recover descriptor version from a PlaceMap's readouts."""
    return descriptor_version_of_readouts(pm.readouts)

#: [AUDIT 2] FIXED cross-image scales for readout comparison -- division
#: only, NO per-view mean/std subtraction (a per-view z-score erases
#: absolute colour/texture identity: red vs green becomes "both average").
#:
#: These are the per-dim population standard deviations of the ETH-80 FIT split
#: readouts (all 32 FIT objects, stored 000-000 + query 090-022 views,
#: n = 9600 Places, label-free -- no outcomes/chance/null involved), derived
#: once and hardcoded; SD_FLOOR 0.05 guards near-constant dims.
#: [2026-12-20 re-fit] recomputed by work/tools/m70_fit_readouts.py:
#: pool_mode=point, frame_mode=radial, all_places=True, n_per_view=all,
#: views=(090-022, 000-000, 045-000), n_total=14400 (96 views), kernel=per_dim
#: (T solved for random-pair mean per-dim agreement == e^-1).
#: [Commit F] ONE-TIME REFIT of the whole table under CURRENT readout
#: definitions (the table was a patchwork: Part-4 extended slots were
#: hand-set PLACEHOLDERs [1D.4], BOUNDARY/SURFACE sector scales predated
#: the Commit-B F14 per-place rescaling -- stale ~4.6x/~2.3x -- and
#: SURFACE[26] predated F11).  Estimator = the original C4 fit
#: (deleted fit_structure.py): per-slot population SD pooled over the
#: ETH-80 FIT split (folder 1 of categories 1..8; base/090-022/warm
#: views at 128px, 24 views, 3600 places), floored at
#: READOUT_SCALE_FLOORS.  Protocol check: STRUCTURE fitted slots
#: 0,1,2,4,5,6 reproduce their C4 literals within 0.5-5.5% and the
#: old 7-dim STRUCTURE temperature reproduces within 4.2% under the
#: identical protocol.  READOUT_TEMPERATURE below was refit with the
#: same seeded protocol (rng 0, 400 base-vs-rot90 pairs/object,
#: feature dims only, mean per-dim agreement = e^-1); the same-object
#: vs cross-object agreement gap was measured before/after (kept:
#: preserved-or-better in all four channels).
READOUT_SCALES: Dict[str, Tuple[float, ...]] = {
    "BOUNDARY": (14.05217244830388, 14.48327867541746, 14.591369100205826, 14.388389992876238, 14.259783311074102, 14.272968620612577, 14.461663815647569, 13.886854043452548, 12.036868514241563, 12.847889549049262, 13.983764312516065, 14.513685406474071, 15.034199612437718, 13.447574967299815, 13.240338123732204, 11.858134316399742, 11.204557696263509, 11.76851065568471, 13.761509714383088, 14.80607693907541, 14.934536186989988, 13.453654387037536, 12.089307832446968, 11.178097997094103, 0.3349175208353211, 0.25, 0.5, 1.7172470582610802, 0.25, 0.25, 0.28860850319070136, 0.19846283304039078, 0.1257432752250153, 0.11471208155803439, 0.1, 0.10184756151011033, 0.11977731958415457, 0.1341874267662379, 0.18640657966357332, 0.20798796161522443, 0.12491471871874531, 0.12020416670013975, 0.10200562847927556, 0.10024646339798432, 0.12104022889374763, 0.13803421672653354, 0.2018409867986602, 1.3521258224850339, 1.070961248217062, 1.4709030875890639, 0.25, 0.5, 0.25, 0.25, 0.5, 0.5, 0.25, 0.25),
    "COLOUR": (11.100520628545304, 36.23146736578976, 11.109203159903595, 36.61124646284322, 11.412756628415181, 37.01061934229441, 11.639000763013804, 37.33930795407569, 11.623524217276232, 37.33244728680464, 11.45019731394318, 37.11845761918204, 11.084530962002829, 36.76064059566534, 11.065491909332566, 36.25675711554369, 10.84312904885004, 34.6984187457133, 11.144898693709447, 36.16215369361099, 11.789319296816874, 37.49701851460606, 12.337473118417346, 37.85263503434773, 12.35633982405856, 37.79968914934816, 11.889884077356212, 37.69132565249431, 11.13492137595709, 36.11957295161741, 10.944455839830532, 34.65308409982086, 10.476125945640804, 32.62337687632161, 11.180440841977408, 34.982087409781975, 12.144811397436232, 37.796894672004356, 12.668164464039833, 38.068338928857166, 12.71605082523033, 38.24607116615052, 12.163720311420827, 37.94839055030002, 11.04122713329411, 35.17721758478887, 10.467759382761438, 32.776818792413515, 0.6899802502726909, 0.6254806379534767, 0.27370292040339234, 26.41332607398292, 10.942181734109056, 36.2594851780082, 19.760283295535096, 5.618445657369279, 25.09348605519196, 0.07731917312994024, 0.07646630155344258, 0.25, 0.1597388584654014),
    "SURFACE": (0.36938866044609636, 0.37092240124677844, 0.3829228269321018, 0.3975377458583782, 0.3980637731189025, 0.3859371930480993, 0.3739885910261041, 0.37128106178328013, 0.3602709290538663, 0.3750065727274046, 0.3944155381747733, 0.4239585350050857, 0.41912574264639213, 0.4072040043362846, 0.3600144249392532, 0.3538669907833073, 0.3335384533091526, 0.360700320501382, 0.3958222710832498, 0.43359469122738903, 0.4474632091366193, 0.3992276711035637, 0.34489609021587175, 0.3293949525718184, 0.23664990255666069, 0.2604150439913025, 0.2745578779241678, 0.2604150439913025, 0.5253431275226284, 0.4524654384603595, 69.11603790772917, 0.8209204110176397, 0.5492432704196468),
    "STRUCTURE": (0.13834052677441866, 0.7020628231553604, 0.7068267841230605, 0.25, 0.30545233479679806, 0.2716050755286603, 0.24531478141001647, 0.23581832901961286, 0.3237111412951016, 0.3294849268866685, 0.22733819028688654, 0.22934194155830365, 0.327768771377654, 0.3370693008268251, 0.2225050889789944, 0.22888593144809447, 0.308182966198174, 0.31693765133140345, 0.22279513887335708, 0.29759885634253147, 0.2154870034474983, 0.21207456390222726, 0.29763772374528, 0.31128201623594, 0.22157394092621002, 0.22160346614482485, 0.3126147835772218, 0.25, 6.997429531281655),
}
#: [v2.1] Physical minimum scale per (channel, slot).  Sparse / bounded
#: flag slots must NEVER collapse to the old 0.05 generic floor: a 0.05
#: scale on a [0, 1] corner fraction turns a single flag mismatch into
#: dz = 20 (exp(-400/T) = 0).  Floors: [0, 1] corner/junction fractions
#: -> 0.25; [-1, 1] signed border ownership -> 0.5; mean activity and
#: local landmark density (bounded physical quantities) -> 0.25; orientation
#: energy bins -> 0.10; shading direction cos/sin -> 0.5.  The 0.05 floor is
#: kept ONLY for genuinely continuous small-scale dims.  m70_fit_readouts
#: applies these floors and m70_patch_contracts validates them.
READOUT_SCALE_FLOORS: Dict[str, Dict[int, float]] = {
    "BOUNDARY": {24: 0.25, 25: 0.25, 26: 0.50, 28: 0.25, 29: 0.25,
                 30: 0.25, 31: 0.10, 32: 0.10, 33: 0.10, 34: 0.10,
                 35: 0.10, 36: 0.10, 37: 0.10, 38: 0.10,
                 #: [1D.4] extended slots 39..57: chroma hist8 bins are
                 #: orientation-energy bins (0.10, like 31..38); frac /
                 #: entropy / harmonic / Gabor are [0,1] -> 0.25;
                 #: imbalance / polarity / autocorr are signed [-1,1]
                 #: -> 0.50.  Log-ratio (47) and curvature moments
                 #: (48, 49) are continuous: SD_FLOOR regime.
                 39: 0.10, 40: 0.10, 41: 0.10, 42: 0.10, 43: 0.10,
                 44: 0.10, 45: 0.10, 46: 0.10, 50: 0.25, 51: 0.50,
                 52: 0.25, 53: 0.25, 54: 0.50, 55: 0.50, 56: 0.25,
                 57: 0.25},
    #: [1D.4] slot 59 chroma_share is a [0,1] fraction -> 0.25;
    #: 57 (signed dL/100) and 58 (dAB/100) are continuous.
    "COLOUR": {59: 0.25},
    "SURFACE": {26: 0.25, 30: 0.25, 31: 0.50, 32: 0.50},
    #: [1D.4] extended tangent/chroma hist bins 7..26 are [0,1]
    #: orientation fractions -> 0.10 bin floor; annulus valid
    #: fraction (27) -> 0.25 (its 0.20 placeholder was below the
    #: physical floor and is raised by the application below);
    #: annulus energy (28) is continuous.
    "STRUCTURE": {3: 0.25, 5: 0.10, 6: 0.10,
                  **{s: 0.10 for s in range(7, 27)}, 27: 0.25},
}
SD_FLOOR: float = 0.05
#: [v2.1] slots above carry their physical floor (not the old 0.05).
for _ch, _dims in READOUT_SCALE_FLOORS.items():
    _vals = list(READOUT_SCALES[_ch])
    for _slot, _floor in _dims.items():
        #: [v2.3 Block A] non-destructive floor: never overwrite a fitted
        #: scale that is already above its physical floor.
        _vals[_slot] = max(float(_vals[_slot]), float(_floor))
    READOUT_SCALES[_ch] = tuple(_vals)

#: [v2.3 Block A] import-time invariant: every live scale is finite, > 0
#: and >= its declared physical floor.
for _ch, _dims in READOUT_SCALE_FLOORS.items():
    for _slot, _floor in _dims.items():
        _v = float(READOUT_SCALES[_ch][_slot])
        if (not math.isfinite(_v)) or _v < float(_floor) - 1e-12:
            raise ImportError(
                "READOUT_SCALES[%s][%d] = %r below physical floor %r"
                % (_ch, _slot, _v, _floor))
for _ch, _vals in READOUT_SCALES.items():
    for _slot, _v in enumerate(_vals):
        if (not math.isfinite(float(_v))) or float(_v) <= 0.0:
            raise ImportError(
                "READOUT_SCALES[%s][%d] must be finite > 0, got %r"
                % (_ch, _slot, _v))

for _ch, _dim in READOUT_DIMS.items():                # fail loud, not -O-able
    if len(READOUT_SCALES.get(_ch, ())) != _dim:
        raise ImportError("READOUT_SCALES[%s] length %d != READOUT_DIMS %d"
                          % (_ch, len(READOUT_SCALES.get(_ch, ())), _dim))
#: [AUDIT 2 / root-cause fix] per-channel similarity TEMPERATURE.
#: [v2.1] Calibrated for the DEFAULT per-dim kernel
#: mean_d exp(-dz_d^2 / T_ch): m70_fit_readouts solves T_ch by bisection
#: so the mean random-pair per-dim agreement equals e^-1 (the legacy
#: exp(-mean dz^2/T) has the same e^-1 target at T = mean random-pair
#: dz^2).  [Commit F] refit label-free on the ETH-80 FIT split
#: (folder 1 of categories 1..8, 8 objects x 400 seeded random
#: cross-view pairs each, base 000-000 vs 090-022, rng 0, over the
#: channel's FEATURE dims with the refit scales above; the pre-F
#: fit32 literals predated the F14 rescaling / F16 saturation /
#: extended dims and no longer solved the e^-1 equation under
#: current readout definitions -- measured miss: BOUNDARY 0.0771
#: vs 0.375 solved, SURFACE 0.4415 vs 1.083).  No outcomes/chance/
#: null involved -- pure distance statistics of the FIT split.
READOUT_TEMPERATURE: Dict[str, float] = {
    "BOUNDARY": 0.15385309059194907, "COLOUR": 0.15216592478002733, "SURFACE": 0.2707661400480721, "STRUCTURE": 0.10443877272193874,
}


for _ch in READOUT_DIMS:
    if READOUT_TEMPERATURE.get(_ch, 0.0) <= 0.0:
        raise ImportError("READOUT_TEMPERATURE[%s] must be > 0" % _ch)


def readout_scales_for(version: str = DEFAULT_DESCRIPTOR_VERSION
                       ) -> Dict[str, Tuple[float, ...]]:
    """Readout scales (v1 fitted; the v2 tables were deleted in Part 3)."""
    if version == "v1":
        return READOUT_SCALES
    raise ValueError("unknown descriptor_version %r" % (version,))


def readout_temperature_for(version: str = DEFAULT_DESCRIPTOR_VERSION
                            ) -> Dict[str, float]:
    """Similarity temperatures (fit-only; never shared across versions)."""
    if version == "v1":
        return READOUT_TEMPERATURE
    raise ValueError("unknown descriptor_version %r" % (version,))


def readout_scale_floors_for(version: str = DEFAULT_DESCRIPTOR_VERSION
                             ) -> Dict[str, Dict[int, float]]:
    """Physical scale floors (v1; v2 floors deleted in Part 3)."""
    if version == "v1":
        return READOUT_SCALE_FLOORS
    raise ValueError("unknown descriptor_version %r" % (version,))

#: Landmark families the master map may declare (Item 2 fills the extractor).
#: [Part 2C-IND] v1 readout slots that are METADATA, not features:
#: BOUNDARY slot 16 (strength) is an energy scalar used as a gate, not
#: a feature dim; COLOUR slots 51..53 are the anchor LAB re-encoding of
#: slots 0..5's a*/b* content (using them double-counts anchor chroma in
#: every COLOUR distance), and slot 56 (coarse chroma mean) is a
#: low-frequency duplicate of the 48 sector cells.  STRUCTURE has no
#: metadata slot (all 7 dims are orientation/position features).
FEATURE_META_DIMS_V1 = {
    "BOUNDARY": (16,),
    "COLOUR": (51, 52, 53, 56),
    #: [Commit C/F11] SURFACE 25 (isotropy = 1-strength) and 27
    #: (strength / mean coherence) retired from features: on the
    #: production lum-only path they are one tensor number written
    #: twice (strength and 1-strength), double-counting orientation
    #: coherence in every SURFACE distance.  Both slots are still
    #: WRITTEN (metadata readings; extract_form_cues reads [27]
    #: directly as its coherence gate).
    "SURFACE": (25, 27),
}


def feature_dims(channel: str):
    """[Part 2C-IND] indices of the FEATURE dims of a channel's v1
    readout (all dims minus FEATURE_META_DIMS_V1).  Channel
    distance/agreement math must run over exactly these dims --
    metadata slots (strength gates, anchor re-encodings,
    coarse duplicates) otherwise dominate or double-count in
    distances."""
    _all = READOUT_DIMS_V1[channel]
    _meta = FEATURE_META_DIMS_V1.get(channel, ())
    return tuple(d for d in range(int(_all)) if d not in _meta)


LANDMARK_FAMILIES = ("corner", "junction", "blob", "peak", "sample")


def _finite(x: Any, name: str) -> float:
    v = float(x)
    if not math.isfinite(v):
        raise ValueError("%s must be finite, got %r" % (name, x))
    return v


def _mod2pi(x: Any, name: str) -> float:
    """Directed-angle normalization: canonical [0, 2*pi). Never fold to pi."""
    return _finite(x, name) % TWO_PI


def _f2(v: Any, name: str) -> Tuple[float, float]:
    seq = tuple(v)
    if len(seq) != 2:
        raise ValueError("%s must be a 2-vector, got %r" % (name, v))
    return (_finite(seq[0], name), _finite(seq[1], name))


def _flist(v: Any, name: str) -> Tuple[float, ...]:
    if v is None:
        return ()
    if isinstance(v, (str, bytes)):
        raise ValueError("%s must be a sequence of floats, got %r" % (name, type(v)))
    return tuple(_finite(x, name) for x in v)


def _schema(d: Mapping[str, Any], want: str) -> None:
    got = d.get("schema")
    if got != want:
        raise ValueError("schema mismatch: expected %r, got %r" % (want, got))


@dataclass(frozen=True)
class Place:
    """One local Patch-Place in one view (Item 2's unit of shared identity)."""
    place_id: str
    view_id: str                    # f"{object_id}:{view_index}"
    object_id: str
    landmark: str                   # one of LANDMARK_FAMILIES
    anchor: Tuple[float, float]     # pixel (x, y) in the view image
    centroid: Tuple[float, float]   # perception-derived object centroid (pixel)
    extent: float                   # active-object extent scale (px), > 0
    frame_angle: float              # DIRECTED frame axis, canonical [0, 2*pi)
    r_norm: float                   # object-centered radius, r/extent, >= 0
    theta: float                    # object-centered angle in the directed frame, [0, 2*pi)
    curvature_norm: float           # scale-normalized supporting curvature
    n_rings: int                    # polar rings in the patch support
    n_sectors: int                  # angular sectors per ring
    #: [v2 / future fovea+3D hook] optional depth slot for the planned
    #: motion-grouped sparse constellation (x, y, z, sigma_z).  Defaults are
    #: inert 0.0: no 2D readout reads them yet, and no 3D machinery exists.
    #:
    #: [M70 Pack 1] ``observable_z`` is the observability gate for those
    #: slots.  HAZARD: ``z = 0.0`` alone is a SENTINEL for "never lifted",
    #: never a measurement of zero depth -- a reader MUST gate on
    #: ``observable_z`` (set True only by a lift whose Depth.observable was
    #: True) before trusting ``z`` / ``sigma_z``.  The default False keeps
    #: every pre-Pack-1 dict / JSON / frozen artifact loading unchanged
    #: (``from_dict`` reads the key with a False fallback, schema unchanged).
    z: float = 0.0
    sigma_z: float = 0.0
    observable_z: bool = False
    #: [Build A2] mask-free soft figure-ground weight in [0, 1].  1.0 means
    #: the figure gate abstained (cluttered / non-uniform backdrop) or the
    #: Place is fully figure; 0.0 means backdrop. Never a hard delete.
    figure_weight: float = 1.0
    #: [Build F2] boundary side-car flags carried on the Place for v2 edges
    #: (corner/junction/border_own/t_junction/vertex_junction/termination).
    #: Empty for v1 so the v1 serialized schema is byte-identical.
    edge_flags: Tuple[Tuple[str, float], ...] = ()
    #: [Commit E/F21] mean border-ownership OWNER-DIRECTION vector
    #: (unit-ish; magnitude = strength-weighted coherence, (0,0) =
    #: absent).  The scalar BOUNDARY[26] keeps its legacy slot; this
    #: vector is the geometric quantity the chord tests consume.
    #: Serialized with a (0,0) fallback for older artifacts.
    border_own_vec: Tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        for name in ("place_id", "view_id", "object_id"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        if self.landmark not in LANDMARK_FAMILIES:
            raise ValueError("landmark %r not in %r" % (self.landmark, LANDMARK_FAMILIES))
        object.__setattr__(self, "anchor", _f2(self.anchor, "anchor"))
        object.__setattr__(self, "centroid", _f2(self.centroid, "centroid"))
        object.__setattr__(self, "border_own_vec",
                           _f2(self.border_own_vec, "border_own_vec"))
        ext = _finite(self.extent, "extent")
        if ext <= 0.0:
            raise ValueError("extent must be > 0, got %r" % (ext,))
        object.__setattr__(self, "extent", ext)
        object.__setattr__(self, "frame_angle", _mod2pi(self.frame_angle, "frame_angle"))
        r = _finite(self.r_norm, "r_norm")
        if r < 0.0:
            raise ValueError("r_norm must be >= 0, got %r" % (r,))
        object.__setattr__(self, "r_norm", r)
        object.__setattr__(self, "theta", _mod2pi(self.theta, "theta"))
        object.__setattr__(self, "curvature_norm", _finite(self.curvature_norm,
                                                           "curvature_norm"))
        z = _finite(self.z, "z")
        sz = _finite(self.sigma_z, "sigma_z")
        if sz < 0.0:
            raise ValueError("sigma_z must be >= 0, got %r" % (sz,))
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "sigma_z", sz)
        if not isinstance(self.observable_z, bool):
            raise ValueError("observable_z must be a JSON boolean")
        if self.observable_z and (not math.isfinite(z) or not math.isfinite(sz)
                                  or sz <= 0.0):
            raise ValueError("observable depth requires finite z and sigma_z > 0")
        fw = _finite(self.figure_weight, "figure_weight")
        if fw < 0.0 or fw > 1.0:
            raise ValueError("figure_weight must be in [0, 1], got %r" % (fw,))
        object.__setattr__(self, "figure_weight", fw)
        flags = tuple((str(k), _finite(v, "edge_flags"))
                      for k, v in (self.edge_flags or ()))
        object.__setattr__(self, "edge_flags", flags)
        for name in ("n_rings", "n_sectors"):
            n = int(getattr(self, name))
            if n < 1:
                raise ValueError("%s must be >= 1, got %r" % (name, getattr(self, name)))
            object.__setattr__(self, name, n)

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "schema": SCHEMA_PLACE, "place_id": self.place_id, "view_id": self.view_id,
            "object_id": self.object_id, "landmark": self.landmark,
            "anchor": list(self.anchor), "centroid": list(self.centroid),
            "extent": self.extent, "frame_angle": self.frame_angle,
            "r_norm": self.r_norm, "theta": self.theta,
            "curvature_norm": self.curvature_norm,
            "n_rings": self.n_rings, "n_sectors": self.n_sectors,
            "z": self.z, "sigma_z": self.sigma_z,
            "observable_z": self.observable_z,
            "figure_weight": self.figure_weight,
            "border_own_vec": list(self.border_own_vec),
        }
        #: v1 keeps the exact old serialization; v2 side-car flags are added
        #: only when present (atomic v2 metadata, no v1 schema break).
        if self.edge_flags:
            out["edge_flags"] = [[k, float(v)] for k, v in self.edge_flags]
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Place":
        _schema(d, SCHEMA_PLACE)
        return cls(place_id=d["place_id"], view_id=d["view_id"], object_id=d["object_id"],
                   landmark=d["landmark"], anchor=tuple(d["anchor"]),
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   frame_angle=d["frame_angle"], r_norm=d["r_norm"], theta=d["theta"],
                   curvature_norm=d["curvature_norm"], n_rings=int(d["n_rings"]),
                   n_sectors=int(d["n_sectors"]), z=float(d.get("z", 0.0)),
                   sigma_z=float(d.get("sigma_z", 0.0)),
                   #: Older schema-v3 artifacts may omit this field.
                   observable_z=(d.get("observable_z", False)
                                 if isinstance(d.get("observable_z", False), bool)
                                 else (_ for _ in ()).throw(ValueError(
                                     "observable_z must be a JSON boolean"))),
                   figure_weight=float(d.get("figure_weight", 1.0)),
                   edge_flags=tuple((str(k), float(v)) for k, v in
                                    (d.get("edge_flags") or ())),
                   border_own_vec=tuple(d.get("border_own_vec")
                                        or (0.0, 0.0)))


@dataclass(frozen=True)
class PlaceReadouts:
    """The four separable per-Place channel readout vectors (Item 2 defines dims)."""
    place_id: str
    boundary: Tuple[float, ...]
    colour: Tuple[float, ...]
    surface: Tuple[float, ...]
    structure: Tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.place_id, str) or not self.place_id:
            raise ValueError("place_id must be a non-empty string")
        object.__setattr__(self, "boundary", _flist(self.boundary, "boundary"))
        object.__setattr__(self, "colour", _flist(self.colour, "colour"))
        object.__setattr__(self, "surface", _flist(self.surface, "surface"))
        object.__setattr__(self, "structure", _flist(self.structure, "structure"))

    def channel(self, name: str) -> Tuple[float, ...]:
        """The one separable readout vector for ``name`` (no cross-channel view)."""
        if name not in CHANNELS:
            raise KeyError("unknown channel %r" % (name,))
        return getattr(self, name.lower())

    @property
    def dims(self) -> Dict[str, int]:
        return {c: len(getattr(self, c.lower())) for c in CHANNELS}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_READOUTS, "place_id": self.place_id,
                **{c.lower(): list(getattr(self, c.lower())) for c in CHANNELS}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceReadouts":
        _schema(d, SCHEMA_READOUTS)
        out = cls(place_id=d["place_id"], boundary=tuple(d.get("boundary", ())),
                  colour=tuple(d.get("colour", ())), surface=tuple(d.get("surface", ())),
                  structure=tuple(d.get("structure", ())))
        #: [Finding B] deserialization must not silently default missing /
        #: short vectors to (): the channel contract is READOUT_DIMS and
        #: [Build F] also accepts the clean v2 descriptor layout.
        dims = {ch: len(getattr(out, ch.lower())) for ch in CHANNELS}
        try:
            descriptor_version_for_dims(dims)
        except ValueError:
            bad = {ch: dims[ch] for ch in CHANNELS
                   if dims[ch] != READOUT_DIMS[ch]}
            raise ValueError("PlaceReadouts dims violate v1/v2 contracts: %r "
                             "(v1 expected %r)" % (bad, READOUT_DIMS))
        return out


@dataclass(frozen=True)
class GeometryEdge:
    """One typed continuity relation between two Places of the SAME view.

    All frame-to-frame quantities obey the Directed Frame Rule: ``bearing`` is
    the signed mod-2pi bearing of ``b`` measured in ``a``'s directed frame
    (canonical [0, 2*pi)), ``distance`` is a continuous normalized length
    (r/extent, never floored).  [M3] ``scale_ratio`` was removed (schema v2):
    within a single view's map it could only ever be the dead constant 0.0.
    """
    a: str
    b: str
    kind: str                      # channel-specific typed relation (see ChannelGeometry)
    weight: float                  # graded, continuous in [0, 1]
    bearing: float                 # signed mod-2pi bearing of b in a's frame
    distance: float                # continuous normalized distance, >= 0
    extra: Tuple[Tuple[str, float], ...] = ()   # kind-specific scalars

    def __post_init__(self) -> None:
        for name in ("a", "b", "kind"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        w = _finite(self.weight, "weight")
        if not (0.0 <= w <= 1.0):
            raise ValueError("weight must be in [0, 1], got %r" % (w,))
        object.__setattr__(self, "weight", w)
        object.__setattr__(self, "bearing", _mod2pi(self.bearing, "bearing"))
        d = _finite(self.distance, "distance")
        if d < 0.0:
            raise ValueError("distance must be >= 0, got %r" % (d,))
        object.__setattr__(self, "distance", d)
        extra = tuple(self.extra or ())
        for pair in extra:
            if len(pair) != 2 or not isinstance(pair[0], str) or not pair[0]:
                raise ValueError("extra entries must be (name, float): %r" % (pair,))
        object.__setattr__(self, "extra",
                           tuple((str(k), _finite(v, "extra.%s" % k))
                                 for k, v in extra))

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_EDGE, "a": self.a, "b": self.b, "kind": self.kind,
                "weight": self.weight, "bearing": self.bearing,
                "distance": self.distance,
                "extra": [list(p) for p in self.extra]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "GeometryEdge":
        _schema(d, SCHEMA_EDGE)
        return cls(a=d["a"], b=d["b"], kind=d["kind"], weight=d["weight"],
                   bearing=d["bearing"], distance=d["distance"],
                   extra=tuple(tuple(p) for p in d.get("extra", ())))


@dataclass(frozen=True)
class ChannelGeometry:
    """One channel's continuity graph over a view's shared Place IDs.

    The four graphs built for a view MUST carry byte-identical ``place_ids``
    sets (the Item-3 gate -- see :func:`assert_shared_place_ids`) while keeping
    distinct typed edges.
    """
    channel: str
    view_id: str
    place_ids: Tuple[str, ...]      # canonical: sorted, unique
    edges: Tuple[GeometryEdge, ...]

    def __post_init__(self) -> None:
        if self.channel not in CHANNELS:
            raise ValueError("channel %r not in %r" % (self.channel, CHANNELS))
        if not isinstance(self.view_id, str) or not self.view_id:
            raise ValueError("view_id must be a non-empty string")
        ids = tuple(sorted(set(self.place_ids)))
        if not ids:
            raise ValueError("place_ids must be non-empty")
        object.__setattr__(self, "place_ids", ids)
        edges = tuple(self.edges)
        known = set(ids)
        for e in edges:
            if not isinstance(e, GeometryEdge):
                raise ValueError("edges must be GeometryEdge instances: %r" % (e,))
            if e.a not in known or e.b not in known:
                raise ValueError(
                    "edge %s->%s references a Place outside place_ids (%s)"
                    % (e.a, e.b, self.channel))
        object.__setattr__(self, "edges", edges)

    @property
    def edge_types(self) -> Tuple[str, ...]:
        return tuple(sorted({e.kind for e in self.edges}))

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_GEOMETRY, "channel": self.channel,
                "view_id": self.view_id, "place_ids": list(self.place_ids),
                "edges": [e.to_dict() for e in self.edges]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ChannelGeometry":
        _schema(d, SCHEMA_GEOMETRY)
        return cls(channel=d["channel"], view_id=d["view_id"],
                   place_ids=tuple(d["place_ids"]),
                   edges=tuple(GeometryEdge.from_dict(e) for e in d.get("edges", ())))


def assert_shared_place_ids(geoms: Mapping[str, ChannelGeometry]) -> None:
    """The Item-3 gate: four channel graphs over one identical Place-ID set."""
    if set(geoms) != set(CHANNELS):
        raise ValueError("expected geometries for exactly %r, got %r"
                         % (CHANNELS, sorted(geoms)))
    ref = None
    ref_ch = None
    for ch in CHANNELS:
        g = geoms[ch]
        if g.channel != ch:
            raise ValueError("geometry %r filed under key %r" % (g.channel, ch))
        if ref is None:
            ref, ref_ch = g.place_ids, ch
        elif g.place_ids != ref:
            only_here = set(g.place_ids) - set(ref)
            only_ref = set(ref) - set(g.place_ids)
            raise ValueError(
                "Place-ID sets differ: %s vs %s (only in %s: %s; only in %s: %s)"
                % (ref_ch, ch, ch, sorted(only_here), ref_ch, sorted(only_ref)))


@dataclass(frozen=True)
class SharedAlignment:
    """THE one shared Place A -> Place B correspondence for a view pair.

    Pose carries anisotropic x/y scale and bounded tilt so 45-90 degree
    out-of-plane ETH-80 views are representable without a rigid-2D rejection.
    ``channel_scores`` are evaluated at THIS SAME pair (per channel, no
    per-channel re-alignment).
    """
    query_view: str
    stored_view: str
    pairs: Tuple[Tuple[str, str], ...]      # (place_a, place_b), sorted by a, one-to-one
    rotation: float                         # canonical [0, 2*pi)
    scale_x: float                          # > 0
    scale_y: float                          # > 0
    translation: Tuple[float, float]
    tilt_deg: float                         # out-of-plane tilt, [-90, 90]
    combined_score: float                   # shared-reference score, finite
    channel_scores: Tuple[Tuple[str, float], ...]   # sorted by channel, finite

    def __post_init__(self) -> None:
        for name in ("query_view", "stored_view"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        pairs = tuple(tuple(p) for p in self.pairs)
        seen = set()
        seen_b = set()
        last = None
        for p in pairs:
            if len(p) != 2 or not all(isinstance(s, str) and s for s in p):
                raise ValueError("pairs entries must be (place_id, place_id): %r" % (p,))
            if p[0] in seen:
                raise ValueError("duplicate query place in shared pairs: %r" % (p[0],))
            #: [Finding A] one-to-one means BOTH sides: a duplicate stored
            #: place would silently alias two query Places onto one target.
            if p[1] in seen_b:
                raise ValueError("duplicate stored place in shared pairs: %r" % (p[1],))
            seen.add(p[0])
            seen_b.add(p[1])
            if last is not None and p[0] < last:
                raise ValueError("pairs must be sorted by query place")
            last = p[0]
        object.__setattr__(self, "pairs", pairs)
        object.__setattr__(self, "rotation", _mod2pi(self.rotation, "rotation"))
        for name in ("scale_x", "scale_y"):
            s = _finite(getattr(self, name), name)
            if s <= 0.0:
                raise ValueError("%s must be > 0, got %r" % (name, getattr(self, name)))
            object.__setattr__(self, name, s)
        object.__setattr__(self, "translation", _f2(self.translation, "translation"))
        tilt = _finite(self.tilt_deg, "tilt_deg")
        if not (-90.0 <= tilt <= 90.0):
            raise ValueError("tilt_deg must be in [-90, 90], got %r" % (tilt,))
        object.__setattr__(self, "tilt_deg", tilt)
        object.__setattr__(self, "combined_score", _finite(self.combined_score,
                                                           "combined_score"))
        scores = tuple((str(c), _finite(s, "channel_score")) for c, s in
                       tuple(self.channel_scores or ()))
        got = [c for c, _ in scores]
        if len(set(got)) != len(got) or any(c not in CHANNELS for c in got):
            raise ValueError("channel_scores must be unique M70 channels: %r" % (got,))
        object.__setattr__(self, "channel_scores", tuple(sorted(scores)))

    @property
    def place_pairs(self) -> Tuple[Tuple[str, str], ...]:
        return self.pairs

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_ALIGNMENT, "query_view": self.query_view,
                "stored_view": self.stored_view,
                "pairs": [list(p) for p in self.pairs],
                "rotation": self.rotation, "scale_x": self.scale_x,
                "scale_y": self.scale_y, "translation": list(self.translation),
                "tilt_deg": self.tilt_deg, "combined_score": self.combined_score,
                "channel_scores": [list(s) for s in self.channel_scores]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SharedAlignment":
        _schema(d, SCHEMA_ALIGNMENT)
        return cls(query_view=d["query_view"], stored_view=d["stored_view"],
                   pairs=tuple(tuple(p) for p in d["pairs"]),
                   rotation=d["rotation"], scale_x=d["scale_x"], scale_y=d["scale_y"],
                   translation=tuple(d["translation"]), tilt_deg=d["tilt_deg"],
                   combined_score=d["combined_score"],
                   channel_scores=tuple(tuple(s) for s in d.get("channel_scores", ())))


@dataclass(frozen=True)
class Evidence:
    """One calibrated per-(channel, class, relation) log-likelihood-ratio entry.

    ``support`` is the count of DISTINCT FIT objects backing the curve (the
    >= 4 gate); ``chance`` is the res16-calibrated zero-signal LLR (== 0.0 at
    chance) that divisive normalization and weak-channel protection read.
    """
    channel: str
    class_: str                       # broad lens/node class the curve covers
    relation: str                     # "" for pure readout/node relations
    log_lr: float                     # calibrated LLR, finite
    chance: float                     # res16 zero-signal LLR, == 0.0 at chance
    support: int                      # distinct FIT objects backing this entry, >= 0
    curve_digest: str                 # digest of the calibration curve of origin

    def __post_init__(self) -> None:
        if self.channel not in CHANNELS:
            raise ValueError("channel %r not in %r" % (self.channel, CHANNELS))
        for name in ("class_", "relation", "curve_digest"):
            v = getattr(self, name)
            if not isinstance(v, str):
                raise ValueError("%s must be a string" % name)
        if not self.class_:
            raise ValueError("class_ must be non-empty")
        object.__setattr__(self, "log_lr", _finite(self.log_lr, "log_lr"))
        chance = _finite(self.chance, "chance")
        if chance != 0.0:
            raise ValueError("chance must be exactly 0.0 (res16 zero-signal), got %r"
                             % (chance,))
        object.__setattr__(self, "chance", chance)
        support = int(self.support)
        if support < 0:
            raise ValueError("support must be >= 0, got %r" % (self.support,))
        object.__setattr__(self, "support", support)

    @property
    def calibrated(self) -> bool:
        """The >= 4 distinct-FIT-objects floor before departing neutral."""
        return self.support >= 4

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_EVIDENCE, "channel": self.channel,
                "class_": self.class_, "relation": self.relation,
                "log_lr": self.log_lr, "chance": self.chance,
                "support": self.support, "curve_digest": self.curve_digest}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Evidence":
        _schema(d, SCHEMA_EVIDENCE)
        return cls(channel=d["channel"], class_=d["class_"], relation=d.get("relation", ""),
                   log_lr=d["log_lr"], chance=d["chance"], support=int(d["support"]),
                   curve_digest=d["curve_digest"])


@dataclass(frozen=True)
class PlaceMap:
    """One view's shared Place map: Places + their four-slot readouts.

    ``centroid``/``extent`` are the perception-derived object frame the
    scale-normalized storage is measured against; ``support_radius`` is the
    patch disk (10-15% of the active object extent) every readout was pooled
    in.  ``places`` and ``readouts`` are parallel, canonical (sorted by
    place_id), and length-matched -- the shared identity Item 3's four
    geometries are keyed by.
    """
    view_id: str
    object_id: str
    centroid: Tuple[float, float]
    extent: float
    support_radius: float
    places: Tuple[Place, ...]
    readouts: Tuple[PlaceReadouts, ...]
    colour_constancy: str = "none"
    #: [Commit D/F17] frame PROVENANCE report: which estimator produced
    #: (centroid, extent, seed_orientation) -- "pixel" / "weighted" /
    #: "graph" / "objectness" / "objectness-graph" ("" = unreported,
    #: legacy constructions).  Distinct from build_place_map's
    #: frame_source PARAMETER ("anchors"/"objectness" selector).
    frame_origin: str = ""
    #: [Commit D/F17] moment anisotropy of the frame cloud in [0, 1]
    #: (0 = isotropic: seed orientation is meaningless; -1 = unreported).
    frame_anisotropy: float = -1.0
    #: [Commit D/F24] the uniform-border verdict this map was built
    #: under (hysteresis input for the tracked lane; False = cluttered
    #: or unreported).
    border_uniform: bool = False

    def __post_init__(self) -> None:
        if self.colour_constancy not in COLOUR_CONSTANCY_MODES:
            raise ValueError(f"unknown colour_constancy {self.colour_constancy!r}")
        for name in ("view_id", "object_id"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        object.__setattr__(self, "centroid", _f2(self.centroid, "centroid"))
        ext = _finite(self.extent, "extent")
        if ext <= 0.0:
            raise ValueError("extent must be > 0, got %r" % (ext,))
        object.__setattr__(self, "extent", ext)
        sr = _finite(self.support_radius, "support_radius")
        if sr <= 0.0:
            raise ValueError("support_radius must be > 0, got %r" % (sr,))
        object.__setattr__(self, "support_radius", sr)
        places = tuple(self.places)
        reads = tuple(self.readouts)
        if not places:
            raise ValueError("places must be non-empty")
        if len(places) != len(reads):
            raise ValueError("places/readouts length mismatch: %d vs %d"
                             % (len(places), len(reads)))
        order = sorted(range(len(places)), key=lambda i: places[i].place_id)
        p2 = tuple(places[i] for i in order)
        r2 = tuple(reads[i] for i in order)
        seen = set()
        for p, r in zip(p2, r2):
            if p.place_id in seen:
                raise ValueError("duplicate place_id %r" % (p.place_id,))
            seen.add(p.place_id)
            if r.place_id != p.place_id:
                raise ValueError("readouts %r misaligned with place %r"
                                 % (r.place_id, p.place_id))
            if p.view_id != self.view_id:
                raise ValueError("place %r belongs to %r, not this map's %r"
                                 % (p.place_id, p.view_id, self.view_id))
        object.__setattr__(self, "places", p2)
        object.__setattr__(self, "readouts", r2)

    @property
    def place_ids(self) -> Tuple[str, ...]:
        return tuple(p.place_id for p in self.places)

    @property
    def by_id(self) -> Dict[str, Place]:
        return {p.place_id: p for p in self.places}

    def readout_by_id(self) -> Dict[str, PlaceReadouts]:
        return {r.place_id: r for r in self.readouts}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_PLACEMAP, "view_id": self.view_id,
                "object_id": self.object_id, "centroid": list(self.centroid),
                "extent": self.extent, "support_radius": self.support_radius,
                "places": [p.to_dict() for p in self.places],
                "readouts": [r.to_dict() for r in self.readouts],
                "colour_constancy": self.colour_constancy,
                #: [Remediation R2] Commit-D provenance/verdict fields
                #: (were dropped on round-trip, resetting
                #: border_uniform hysteresis input to False).
                "frame_origin": self.frame_origin,
                "frame_anisotropy": self.frame_anisotropy,
                "border_uniform": bool(self.border_uniform)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceMap":
        _schema(d, SCHEMA_PLACEMAP)
        return cls(view_id=d["view_id"], object_id=d["object_id"],
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   support_radius=d["support_radius"],
                   places=tuple(Place.from_dict(p) for p in d["places"]),
                   readouts=tuple(PlaceReadouts.from_dict(r) for r in d["readouts"]),
                   colour_constancy=d.get("colour_constancy", "none"),
                   #: [Remediation R2] fallbacks = dataclass defaults
                   #: for pre-R2 artifacts.
                   frame_origin=str(d.get("frame_origin", "") or ""),
                   frame_anisotropy=float(d.get("frame_anisotropy", -1.0)),
                   border_uniform=bool(d.get("border_uniform", False)))

```

### `contracts/digests.py:1-27`

```python
"""Content identities for runtime settings and local source files."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable


def source_digest(root: Path, names: Iterable[str]) -> str:
    """Hash relative paths and normalized file contents in a stable order."""
    h = hashlib.sha256()
    for name in sorted(names):
        path = root / name
        data = path.read_bytes() if path.is_file() else b"<missing>"
        h.update(name.encode() + b"\0")
        h.update(hashlib.sha256(data.replace(b"\r\n", b"\n")).digest())
    return h.hexdigest()


def settings_digest() -> str:
    """Hash the current values of the declared live production parameters."""
    import contracts._text as P
    import contracts._text as _text

    names = sorted(name for name in vars(_text) if name.isupper() and not name.startswith("_"))
    values = tuple((name, getattr(P, name)) for name in names)
    return hashlib.sha256(repr(values).encode()).hexdigest()

```

### `contracts/geometry_ops.py:1-44`

```python
"""Pure, stateless geometry helpers for matching/m70.

[Part 2C-GEO] unified dead-helper removal: this module previously also
carried ``axial_wrap``, ``axial_mean``, ``assoc_pair_geometry``,
``footprint`` and ``containment_values``.  A full-tree audit showed NO
production caller for any of them (they were exercised only by their
own hygiene tests; the live axial utilities are continuity's
``_wrap``/``_axial_diff``/``_wrap_signed_pi``).  They are removed
rather than kept as speculative API surface.  The sole survivor is
``size_ratio``, consumed by ``dorsal`` for looming growth.  Every
helper is pure (no Binder state) and returns ``None`` for a missing
measurement instead of a fabricated zero.
"""
from __future__ import annotations

import math
from typing import Optional

__all__ = [
    "size_ratio",
]


def size_ratio(parent_scale: float, child_scale: float,
               parent_extent: Optional[float] = None,
               child_extent: Optional[float] = None) -> Optional[float]:
    """log2(child / parent) from declared scales, else measured extents.

    Two positive declared scales win.  Otherwise two positive measured
    extents are used.  If neither pair is available the ratio is ``None``
    (missing measurement), never log2(1) = 0.
    """
    try:
        ps, cs = float(parent_scale), float(child_scale)
    except (TypeError, ValueError):
        ps = cs = 0.0
    if math.isfinite(ps) and math.isfinite(cs) and ps > 0.0 and cs > 0.0:
        return math.log2(cs / ps)
    if (parent_extent is not None and child_extent is not None
            and math.isfinite(float(parent_extent))
            and math.isfinite(float(child_extent))
            and float(parent_extent) > 0.0 and float(child_extent) > 0.0):
        return math.log2(float(child_extent) / float(parent_extent))
    return None

```

### `contracts/graded_features.py:1-90`

```python
"""Lossless named attribute features on a physical FRAME signature.

A feature retains the WHOLE quantized tuple and population of its source.  It
is not a bin echo, not a new anonymous axis, and not a change to frame identity.
The source class's existing unit/circular/identity registrations govern its
comparison.  Attachment names are canonical typed strings, never repr/id.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import math
import struct
from contracts.types import TypedSignature


def serialize_feature_payload(features) -> bytes:
    """Typed, lossless binary64 encoding used only for feature-aware IDs."""
    def pack(value):
        if value is None:
            return b'n'
        if isinstance(value, bool):
            return b'b' + bytes((value,))
        if isinstance(value, int):
            data = str(value).encode('ascii')
            return b'i' + struct.pack('<Q', len(data)) + data
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError('non-finite feature float')
            return b'f' + struct.pack('<d', value)
        if isinstance(value, (str, bytes)):
            data = value.encode('utf-8') if isinstance(value, str) else value
            return (b's' if isinstance(value, str) else b'y') + struct.pack('<Q', len(data)) + data
        if isinstance(value, (tuple, list)):
            return b't' + struct.pack('<Q', len(value)) + b''.join(pack(v) for v in value)
        raise TypeError(f'unsupported feature payload type: {type(value).__name__}')
    return pack(tuple(feature.key() for feature in features))


@dataclass(frozen=True)
class NamedFeature:
    name: str
    source_lens: str
    signature: TypedSignature
    attachment: Tuple[Tuple[str, object], ...] = ()
    def key(self):
        return (self.name, self.source_lens, self.signature.kind,
                self.signature.class_, self.signature.relation,
                tuple(self.signature.quantized),
                tuple(tuple(v) for v in self.signature.population), self.attachment)

def with_features(sig: TypedSignature, features) -> TypedSignature:
    from dataclasses import replace
    old = getattr(sig, "_named_features", ())
    # TypedSignature equality intentionally ignores population, so using a
    # set of NamedFeatures would discard distinct graded measurements.
    by_key = {f.key(): f for f in (*old, *tuple(features))}
    allf = [by_key[k] for k in sorted(by_key)]
    out = replace(sig)
    object.__setattr__(out, "_named_features", tuple(allf))
    return out

def feature_similarity(a: TypedSignature, b: TypedSignature, base: float) -> float:
    if not a.compatible(b):
        return float(base)
    from collections import defaultdict
    fa, fb = defaultdict(list), defaultdict(list)
    for f in getattr(a, "_named_features", ()):
        fa[(f.name, f.source_lens)].append(f)
    for f in getattr(b, "_named_features", ()):
        fb[(f.name, f.source_lens)].append(f)
    if not fa and not fb:
        return base
    vals = []
    for name in sorted(set(fa) | set(fb)):
        left, right = fa.get(name, []), fb.get(name, [])
        if not left or not right:
            vals.append(0.0)
        elif len(left) == len(right) == 1:
            vals.append(left[0].signature.similarity(right[0].signature))
        else:
            # Repeated measurements of one named feature retain their full
            # populations and receive an exact, symmetric assignment. An
            # unmatched feature contributes zero, rather than disappearing.
            from scipy.optimize import linear_sum_assignment
            matrix = [[x.signature.similarity(y.signature) for y in right]
                      for x in left]
            rows, cols = linear_sum_assignment(matrix, maximize=True)
            vals.append(sum(matrix[i][j] for i, j in zip(rows, cols))
                        / max(len(left), len(right)))
    return 0.5 * float(base) + 0.5 * sum(vals) / len(vals)

```

### `contracts/graph_keys.py:1-174`

```python
"""Deterministic key and kNN helpers salvaged from orchestration/binder.py.

Pure stateless implementations: no ConceptGraph cache mutation, no Binder
state, explicit ``None`` when a distance is unmeasured, and deterministic
tie-breaking by node id.  Large point sets should use a spatial index; the
notes on each function say when the implementation is an exact small-N
reference.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "canonical_node_key",
    "canonical_pair_key",
    "content_key_index",
    "median_nn_distance",
    "effective_degree_radius",
    "symmetric_knn_filter",
]


def _pattern_table(source: Any) -> Mapping[Any, int]:
    if hasattr(source, "items"):
        return source
    table = getattr(source, "_pattern_node_id_by_key", None)
    return table or {}


def canonical_node_key(source: Any, nid: int) -> Tuple[Any, ...]:
    """Order-independent content key of a node (no build-order dependence).

    ``source`` is either a ``{(lens, sig_hash): nid}`` mapping or an object
    exposing ``_pattern_node_id_by_key``.  Pure and stateless: no cache is
    written onto the graph.  The inverse lookup is a linear scan of the table
    (O(pattern count)); precompute :func:`content_key_index` when keying many
    nodes in a loop.  Falls back to the numeric id when no pattern exists.
    """
    table = _pattern_table(source)
    target = int(nid)
    for key, got in table.items():
        if int(got) == target:
            return (str(key[0]), bytes(key[1]))
    return ("", b"", target)


def content_key_index(source: Any) -> Dict[int, Tuple[Any, ...]]:
    """Precompute ``nid -> canonical content key`` once (deterministic)."""
    table = _pattern_table(source)
    out: Dict[int, Tuple[Any, ...]] = {}
    for key in sorted(table, key=lambda k: (str(k[0]), bytes(k[1]))):
        nid = int(table[key])
        out.setdefault(nid, (str(key[0]), bytes(key[1])))
    return out


def canonical_pair_key(source: Any, u: int, v: int) -> Tuple[Any, ...]:
    """Order-independent content key of an unordered node pair."""
    a = canonical_node_key(source, u)
    b = canonical_node_key(source, v)
    return (a, b) if a <= b else (b, a)


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    k = min(len(a), len(b))
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(k)))


def median_nn_distance(points: Iterable[Optional[Sequence[float]]]
                       ) -> Optional[float]:
    """Median nearest-neighbour Euclidean distance among positioned points.

    Returns ``None`` for fewer than two finite points (no fake zero).  This is
    the exact small-N reference implementation: it is O(N^2) over points, so
    for large N use a spatial index / kNN structure or bound the candidate
    set first.  Coordinates may be any dimension (common dimensions used).
    """
    pts: List[Tuple[float, ...]] = []
    for p in points:
        if p is None:
            continue
        try:
            q = tuple(float(x) for x in p)
        except (TypeError, ValueError):
            continue
        if q and all(math.isfinite(x) for x in q):
            pts.append(q)
    if len(pts) < 2:
        return None
    nn_dists: List[float] = []
    for i, pi in enumerate(pts):
        best = math.inf
        for j, pj in enumerate(pts):
            if i == j:
                continue
            d = _dist(pi, pj)
            if d < best:
                best = d
        if math.isfinite(best):
            nn_dists.append(best)
    if not nn_dists:
        return None
    nn_dists.sort()
    mid = len(nn_dists) // 2
    if len(nn_dists) % 2 == 1:
        return nn_dists[mid]
    return 0.5 * (nn_dists[mid - 1] + nn_dists[mid])


def effective_degree_radius(l_med: Optional[float], *,
                            kappa: float = 1.5,
                            floor: float = 1e-6) -> float:
    """Scale-adaptive radius ``max(kappa * l_med, floor)``.

    ``l_med`` is the scene median nearest-neighbour distance; ``None`` or a
    non-positive value returns the explicit floor.  Pure stateless replacement
    for the Binder method that read ``self._step_l_med`` and P constants.
    """
    if l_med is None or not math.isfinite(float(l_med)) or float(l_med) <= 0.0:
        return float(floor)
    return max(float(kappa) * float(l_med), float(floor))


def symmetric_knn_filter(candidates: List[Tuple],
                         k: int,
                         node_positions: Optional[Mapping[int, Sequence[float]]] = None
                         ) -> List[Tuple]:
    """Keep the symmetric UNION of both endpoints' k nearest candidates.

    Candidates are tuples whose first two entries are endpoint ids and whose
    third (optional) entry is a salience.  Neighbours are ranked by Euclidean
    distance when both endpoints have valid positions (dimension-agnostic),
    else by salience descending; node id is the final deterministic tie-break.
    An edge survives when EITHER endpoint names the other among its own k
    nearest, making the result independent of candidate order.  ``k <= 0``
    returns the input list object unchanged.

    Complexity: one pass over candidates plus a per-node ranking of its
    incident edges (O(E + sum_v deg(v) log deg(v))); no all-pairs candidate
    scan and no spatial-index requirement because the candidate graph is
    supplied.  For large coordinate clouds build positions via a spatial hash
    first if many non-candidate pairs must be excluded.
    """
    if k is None or int(k) <= 0 or len(candidates) <= 1:
        return candidates
    k = int(k)
    nbrs: Dict[int, Dict[int, Tuple]] = {}
    for c in candidates:
        a, b = int(c[0]), int(c[1])
        if a == b:
            continue
        sal = float(c[2]) if len(c) > 2 else 0.0
        dist: Optional[float] = None
        if node_positions is not None:
            pa, pb = node_positions.get(a), node_positions.get(b)
            if (pa is not None and pb is not None
                    and len(pa) >= 2 and len(pb) >= 2):
                dist = _dist(pa, pb)
        rank_a = (0, dist, -sal, b) if dist is not None else (1, -sal, b)
        rank_b = (0, dist, -sal, a) if dist is not None else (1, -sal, a)
        prev_a = nbrs.setdefault(a, {}).get(b)
        if prev_a is None or rank_a < prev_a:
            nbrs[a][b] = rank_a
        prev_b = nbrs.setdefault(b, {}).get(a)
        if prev_b is None or rank_b < prev_b:
            nbrs[b][a] = rank_b
    kept_pairs = set()
    for node, rels in nbrs.items():
        for other, _rk in sorted(rels.items(), key=lambda kv: kv[1])[:k]:
            kept_pairs.add((min(node, other), max(node, other)))
    return [c for c in candidates
            if (min(int(c[0]), int(c[1])), max(int(c[0]), int(c[1])))
            in kept_pairs]

```

### `contracts/graph_types.py:1-168`

```python
"""core/graph_types.py -- the subgraph type shared by matching,
memory and orchestration (Subgraph, edge_params_for,
anchor_positions_for).

MOVE ONLY from prediction.py. Because `core/` sits beneath every
layer, matching and memory no longer need `prediction` to name a
graph, which deletes several cycle edges at once.
"""
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple, FrozenSet
from contracts.schema import EdgeParams
from contracts.types import EdgeType

@dataclass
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



def _canonical_edge_key(src: int, dst: int, et) -> Tuple[int, int, Any]:
    """[Pass 24] Canonical (src, dst, type) key for a concept-graph edge.

    Undirected channels are stored under (min, max) by ConceptGraph.upsert_edge,
    so a reader must canonicalize the same way or the lookup silently misses.
    Directed channels keep (src, dst) order.

    [Q3 bug fix] This function used to fall off the end for every DIRECTED
    edge type, returning None. `edge_params_for` then did
    ``out.setdefault(None, params)`` for each directed edge, so the whole
    directed population's EdgeParams collapsed onto one None key (first
    writer wins) and every later reader's ``edge_params.get((u, v, et))``
    missed. The symptom was found on the Q3 two-panel composites: a
    sign=-1 EDGE_BORDER_OWNERSHIP mixture under the None key while the 11
    positive border-ownership edges of the same subgraph read back as
    ``params=None``. Every other canonicalizer in the tree (memory/cores.py,
    memory/content.py, consolidator.py, mapper.py) returns the edge unchanged
    for the directed case; this one now does the same.
    """
    from contracts.types import UNDIRECTED_EDGE_TYPES

    if et in UNDIRECTED_EDGE_TYPES:
        return (min(src, dst), max(src, dst), et)
    return (src, dst, et)

```

### `contracts/hashing.py:1-181`

```python
"""core/hashing.py -- pure serialization, hashing and numeric utilities.

MOVE ONLY. Function bodies extracted VERBATIM from primitives.py by _reorg_move1_core.py, so the hashing contract is
unchanged. primitives.py re-exports from here. Zero project imports by
contract.
"""
from __future__ import annotations

import hashlib
import math
import struct
from typing import Any, Dict, List

_SERIALIZE_INT_CACHE = {}
_SERIALIZE_INT_CACHE_MAX = 1_000_000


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

def serialize_bytes(b: bytes) -> bytes:
    """Length-prefixed byte-string serialization.

    Note: serialize_bytes(b"") and serialize_int(0) produce identical bytes
    (both are 8 zero bytes). Callers know which type they are passing; the
    collision is theoretical. A future revision that requires type-tagged
    serialization would need to add a tag to both functions consistently.
    """
    return serialize_int(len(b)) + b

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

def serialize_set(elems: List[bytes]) -> bytes:
    """Length-prefixed, order-independent set serialization.

    Elements are sorted lexicographically before joining, so set iteration
    order does not affect the output. Length-prefixed for the same
    ambiguity-elimination reason as serialize_tuple.
    """
    return serialize_int(len(elems)) + b"".join(sorted(elems))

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

def hash_64_signed(data: bytes) -> int:
    """64-bit hash masked to fit in Py_ssize_t (positive signed 64-bit).

    Use this for any value that will be returned from `__hash__`. Using
    the raw `hash_64` for that purpose causes silent truncation by
    CPython's `PyLong_AsSsize_t`, breaking the contract
    `hash(obj) == obj._hash_cache`.
    """
    return hash_64(data) & 0x7FFFFFFFFFFFFFFF

def hash_128(data: bytes) -> bytes:
    """Canonical 128-bit byte hash: first 16 bytes of SHA-256.

    Returns a fixed-length byte value suitable for dictionary keys,
    comparison, and serialization. Unlike hash_64 (which returns an
    int), hash_128 is a byte value so it composes cleanly with the
    spec's canonical-hash-as-bytes convention (§4.12, §4.13, §4.14).

    Used exclusively for:
      - Canonical subgraph hashing (WL refinement output, §4.12)
      - Detection-set hashing (cross_section_key, §4.14)
      - CANONICAL signature node-identity hashing (§4.13)

    NOT used to construct TypedSignature.hash_value. That value is
    always produced by hash_64 (§4.13 "Hash function terminology").

    Collision bound at 2^-128: with L entries, P_any_random_collision
    <= L^2 * 2^-128. For L = 10^6, P ~ 10^-26. Collisions are treated
    as terminal errors, not engineered around (§4.12).
    """
    return hashlib.sha256(data).digest()[:16]

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def heaviside(x: float) -> int:
    return 1 if x >= 0 else 0


# --- moved from binder.py (Move 3c): pure helpers that the derived
# lenses need, so they no longer import binder at all -----------
def _detection_sort_key(d: Detection) -> Tuple[Any, ...]:
    return (
        d.k,
        _node_signature_hash(d.sigma),
        serialize_value(d.alpha),
        d.t,
    )

def _node_signature_hash(sigma: TypedSignature) -> bytes:
    """§4.13: OPAQUE → serialize_int(hash_value); CANONICAL → hash_128."""
    if sigma.kind == "OPAQUE":
        return serialize_int(sigma.hash_value)
    if sigma.kind == "CANONICAL":
        return hash_128(sigma.serialize())
    raise ValueError(f"Unknown sigma kind: {sigma.kind}")


```

### `contracts/junction_families.py:1-2`

```python
"""Additional physical junction kinds, separate from the historical U20 pin."""
JUNCTION_FAMILY_EXTENSIONS = ("L", "Arrow")

```
