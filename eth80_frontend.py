"""Image -> match graph, by the repository's OWN front end.

This module contains NO perception or binding logic of its own.  For one
image it performs the perception + binding half of one ``Pipeline.step`` on a
fresh ``ConceptGraph``, calling the same objects the pipeline calls, in the
same order:

  1. ``Observation2D.from_image(img, rich=False)``
  2. ``dynamics.settle.SettleLoop.step``         (the V1 lens tier, through
     the raw-image settle route exactly as ``Pipeline._settle_loop_step``
     calls it; it owns the single ``SensoryFloor.step``)
  3. ``orchestration.pipeline.surround_suppress`` (as ``Pipeline.step`` does
     when ``P.HIGHER_LENS_ENABLED``)
  4. ``Binder.step``                             (every V1 edge channel,
     including ``_run_co_located``)
  5. the higher lens tier, in ``declared_lens_order()``, each lens invoked
     through ``Pipeline._run_higher_lens`` itself, followed by the
     ``bind_intra_step`` / ``emit_pending_edges`` choreography transcribed
     from ``Pipeline.step`` (orchestration/pipeline.py, "[P0-1] THE TIER IS
     DRIVEN BY THE DECLARED INPUTS")
  6. ``StatePatternIndex.record``                (the pipeline's own
     situation-window ``Subgraph`` builder: induced edges, ``edge_params_for``,
     ``anchor_positions_for``)

WHY NOT ``Pipeline`` ITSELF.  ``Pipeline.__init__`` needs an environment, the
action repertoire, the prediction module, the utility engine and the
consolidator; none of them is in the export.  Steps 1-6 need none of them.

WHAT IS *NOT* REPRODUCED (stated, not hidden):
  * top-down feedback.  The settle loop runs, but on a fresh graph there are
    no concepts, hence no hypotheses and no attentional gain: its later
    iterations only re-run the V1 lenses against their own hysteresis state.
  * the recognition / operator / chunk lenses (``derived_lenses.step_13..16``):
    they emit from crystallised concepts, and a fresh graph has none.
  * multi-step episodes and actions.  One step per image: there are no Action
    nodes and Onset collapses to a single node.

``rich=False`` is the contour-only observation mode the repository's own
gate/cache paths use; under it the Color lens takes the legacy RGB path
(class ``COLOR_LEGACY``), which is the writer set the handoff describes
(``TEXTURE``, ``BOUNDARY_ANCHORED``, ``POSITION``, ``COLOR_LEGACY``, ``ONSET``).

The result is cached on disk, keyed by the image bytes and by the bytes of
every perception / binding source file, so a matcher-only change re-uses the
cache and a front-end change invalidates it automatically.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401  (must be first)

import hashlib
import io
import logging
import os
import pickle
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import numpy as np

from _bootstrap import CACHE_DIR, DATA_DIR, ROOT

#: Source files whose bytes decide what the front end emits.  A change to any
#: of them invalidates the graph cache.  The matcher USED to be deliberately
#: absent; the closure audit showed the matcher is on the build path, so it is
#: covered now.
# [MISSION 5 / 0d] THE DIGEST MUST COVER THE IMPORT CLOSURE OF THE BUILD PATH.
#
# The closure was computed by walking imports from build_graph over repository
# files (Topology/placement_cacheclosure_m5.py).  The old list covered
# perception/, lenses/, parameters/, core/, dynamics/ and four files -- and
# silently omitted, among others, eth80_frontend.py ITSELF, sensory_floor.py,
# derived_lenses.py, consolidator.py, Topology/guard.py, _bootstrap.py, and the
# whole of matching/, memory/, learning/ and action/.  An edit to any of those
# would have been served a stale graph: the key did not move while the graph did.
_FRONTEND_SOURCE_DIRS = ("perception", "lenses", "parameters", "core",
                         "dynamics",
                         # added by the closure audit
                         "matching", "memory", "learning", "action")
_FRONTEND_SOURCE_FILES = ("orchestration/binder.py",
                          "orchestration/pipeline.py",
                          "concept_graph.py",
                          "diagnostics/eth80_frontend.py",
                          # added by the closure audit
                          "eth80_frontend.py",
                          "eth80_split.py",
                          "sensory_floor.py",
                          "derived_lenses.py",
                          "consolidator.py",
                          "_bootstrap.py",
                          "Topology/guard.py")

#: Parameters the FRONT END's output depends on that a diagnostic may set at
#: run time (`eth80_benchmark.run_config`).  They are part of the cache key.
_FRONTEND_SWITCHES = (
                      "PLACEMENT_DENSE_OWNER_PLACES",
                      #: [M39B / item 5] THE INTERIOR FIELD IS ON THE BUILD PATH (`fragment_ownership`,
                      #: `lenses/v4`), and these two move the graph it produces: measured on
                      #: `apple1-000-000`, flipping `INTERIOR_CHROMA_BARRIER` moved the graph from
                      #: 917 nodes / 3,260 edges to 940 / 3,371 while `key_for` did not change --
                      #: a cached graph would have been served across the flip.  They keyed the
                      #: FIELD cache (`interior_fingerprint`) and nothing keyed the GRAPH cache.
                      "INTERIOR_CHROMA_BARRIER",
                      "INTERIOR_EDGE_ABS_MIN",
                      #: [M39B / item 5] the turn ambiguity band, now a declared parameter.
                      "TURN_AMBIGUOUS_DEG",
                      #: [M39B / item 6c] the grey transfer: it changes every lens on the path.
                      "GREY_FORM",
                      #: [M48 / A(b)] the illuminant's luminance: BT.601 on encoded values (off)
                      #: or BT.709 on linear light (on).  Declared here so the GRAPH cache key moves
                      #: with it, exactly as GREY_FORM above does.
                      "PLACEMENT_ILLUMINANT_LINEAR",
                      #: [M61 / R5] THE MATERIAL CLIQUE MOVES THE EMITTED GRAPH and was NOT in this
                      #: key.  It prunes TEXTURE_BOUNDARY_EDGE and BORDER_OWNERSHIP_EDGE candidates
                      #: inside `Binder._material_clique`, so the graph it produces depends on it --
                      #: yet every K served the SAME cached graph.  Measured: the emitted census on
                      #: `apple/1` was byte-identical at K=0 and K=6 (38,571 edges both ways), and the
                      #: binder was never even entered on a warm cache.  Any 4a read taken before this
                      #: line would have compared K against itself.
                      "MATERIAL_CLIQUE_KNN_K",
                      "MATERIAL_DIVERGENCE_FLOOR",
    #: [M48 / Step 3] the pooled seed reads parameters on the matcher path that the build-path
    #: scanner covers; declared here so a cached graph can never be served across a seed flip.
    "PLACEMENT_POOL_SEED",
    "PLACEMENT_POOL_SEED_FLOOR",
    "PLACEMENT_POOL_SEED_ALPHA",
    "PLACEMENT_POOL_SEED_TOP",
    "PLACEMENT_POOL_SEED_Q",
    "PLACEMENT_POOL_SEED_Z",
    "PLACEMENT_POOL_COMBINED",
    "PLACEMENT_POOL_MAXPOOL",
    "PLACEMENT_PLACE_SIG",
    "PLACEMENT_PLACE_SIG_GATED",
    "PLACEMENT_PLACE_SIG_MAXPOOL",
    "PLACEMENT_PLACE_SIG_SURFACE",
    "PLACEMENT_PLACE_SIG_CURVE",
    "PLACEMENT_PLACE_SIG_RELATIONS",
    "PLACEMENT_PLACE_SIG_MEMBERSHIP",
    "OBSERVATION_RETINEX_ON_SPARSE",
    "INTERIOR_TEXTURE_BARRIER",
    "CHROMATIC_ORIENTED_BANK",
    #: [M64 / PHASE 2.2] the chromatic Gabor bank's opponent source: raw vs the
    #: color_constancy-corrected opponent.  It changes every chromatic Gabor response and
    #: therefore the graph, so the cache key must move with it.
    "CHROMATIC_OPPONENT_COLOR_CONSTANCY",
    #: [M64 / PHASE 2.2] the polarity lens's rich-vs-field path: it changes the polarity
    #: value every Polarity node carries, so the graph (and every edge derived from it)
    #: differs and the cache key must move with it.
    "POLARITY_RICH_FIELD_UNIFIED",
    #: [M57 / B3.1] the chromatic bank's plane scaling: it multiplies every chromatic Gabor
    #: response, so the graph built under it is a different graph and must key the cache.
    "LEGACY_REPRO_CHROMATIC_BANK_DIV255",
    "CHROMATIC_BANK_RESCALE",
    #: [M57 / B3.3] the texture/colour split of the texture-boundary lens: it decides the
    #: 8-slot signature of every `TextureBoundary` node and of every `ColorBoundary` node, and
    #: the edge payloads that read them.
    "TEXTURE_BOUNDARY_GABOR",
                      "PLACEMENT_DENSE_CORRESPONDENCE",
                      # [MISSION 15] the placement PAYLOAD switches read on the
                      # build path but declared nowhere: the endpoint list, the
                      # slot admission order and its judged counting, the empty-bin
                      # rule and its min count.  Mission 14's audit found six such
                      # reads; `tests/test_m14_switch_digest.py` refuses to let a
                      # cached graph be served across them.
                      # [MISSION 16] the keypoint class constitution: it changes
                      # the SIGNATURE every keypoint node carries, so the graph
                      # (and every edge weight derived from it) differs and the
                      # cache key must move with it.  Declared BEFORE any graph or
                      # match is built under it.
                      "KP_GRADED_SIMILARITY",
                      "KP_GRADED_VARIANT",
                      "KP_GRADED_POPULATION",
                      "KP_GRADED_POP_VARIANT",
                      # M16: read while a graph is built (the frozen bundle is loaded
                      # and the LLR table may be projected), so a cached graph must
                      # not be served across a change of either.
                      "PLACEMENT_LLR_MONOTONE",
                      "PLACEMENT_FREEZE_GUARD_SUPPORT",
                      # M17: the table selector and the place-regime context levers.
                      # Both change what an edge weighs, so a cached graph may not be
                      # served across a change of either.
                      "PLACEMENT_LLR_TABLE_M17",
                      "PLACEMENT_CONTEXT_M17",
                      "PLACEMENT_CONTEXT_M17_ITERS",
                      "PLACEMENT_CONTEXT_M17_MARGIN",
                      "PLACEMENT_CONTEXT_M17_MAX_RIVALS",
                      "PLACEMENT_CONTEXT_M17_RIVAL_TOL",
                      "PLACEMENT_CONTEXT_M17_MUTUAL",
                      "PLACEMENT_CONTEXT_ASSIGN",
                      "PLACEMENT_CONTEXT_ASSIGN_LAMBDA",
                      "PLACEMENT_CONTEXT_ASSIGN_ITERS",
                      "PLACEMENT_CONTEXT_CONSENSUS",
                      "PLACEMENT_CONTEXT_CONSENSUS_TOL",
                      "PLACEMENT_CONTEXT_CONSENSUS_MODES",
                      "PLACEMENT_CONTEXT_CONSENSUS_LAMBDA",
                      "PLACEMENT_CONTEXT_CONSENSUS_SOFT",
                      "PLACEMENT_CONTEXT_CONSENSUS_BONUS",
                      "PLACEMENT_CAND_CAP",
                      "PLACEMENT_NODE_DESC",
                      "PLACEMENT_NODE_DESC_K",
                      "PLACEMENT_NODE_DESC_W",
                      "PLACEMENT_NODE_DESC_MAXCELLS",
                      # [MISSION 30] the colour supplement: the matcher's three-term blend
                      # (weight) and its switch.  Declared BEFORE any graph or match is built
                      # under them; the pair cache and the graph cache key move with them.
                      "PLACEMENT_NODE_COLOUR",
                      "PLACEMENT_NODE_COLOUR_W",
                      #: [M64 / PHASE 2R.1] the L* weight and the label-free sigma of
                      #: the CIELAB ring distance (PC.similarity_lab).  They change the
                      #: colour term's score, so the matcher cache key moves with them.
                      "PLACEMENT_NODE_COLOUR_LAM_L",
                      "PLACEMENT_NODE_COLOUR_SIGMA",
                      "PLACEMENT_CAP_ADAPTIVE",
                      "PLACEMENT_CAP_DEDUP",
                      "PLACEMENT_M19",
                      "PLACEMENT_M19_W",
                      "PLACEMENT_M19_K",
                      "PLACEMENT_CAP_ADAPTIVE_K",
                      "PLACEMENT_CAP_ADAPTIVE_MAX",
                      "PLACEMENT_LLR_TABLE_PATH",
                      "PLACEMENT_LLR_TABLE_M18",
                      "KP_POPULATION_PAYLOAD_STRICT",
                      # [M36 / AUDIT] the audited-measurement switches.  Each one
                      # changes a slot value a node carries (and therefore every
                      # edge weight and match derived from it), so a cached graph
                      # built under one value must never be served under another.
                      "BOUNDARY_CIRCULARITY_RADIAL",
                      "RICH_REGULARITY_CORRELATION",
                      "RICH_TEXTURE_ABSENT",
                      "RICH_ROUGHNESS_FULL_SCALE",
                      "KP_ANISOTROPY_RATIO",
                      "KP_NOISE_FLOOR_K",
                      "LENS_AREA_FROM_SHAPE",
                      "LENS_ANCHOR_RESOLUTION",
                      "FE_L6_SIGMA_CONTENT",
                      "FE_CONTENT_PLACES",
                      "PLACEMENT_M15_PLACES",
                      "PLACEMENT_M15_PLACE_LENSES",
                      "PLACEMENT_SLOT_ADMIT_CHECKABLE_FIRST",
                      "PLACEMENT_SLOT_COUNT_JUDGED",
                      "PLACEMENT_LLR_EMPTY_BIN_NEUTRAL",
                      "PLACEMENT_LLR_MIN_BIN_COUNT",
                      "FIELD_BORDER_DISCARD_PER_CHANNEL",
                      "BINDER_COMPLETE_POSITION_MAP",
                      "GRAPH_STAGE6_RELATIONS",
                      "GRAPH_CONTOUR_SUCCESSOR",
                      "ATTACHMENT_EVERY_NAMED_HOST",
                      "FE_L3_SPINE", "FE_L4_JUNCTIONS",
                      "FE_SUBPIXEL_PEAK_POS",
                      # [MISSION 5 / STAGE 2] moves every Gabor anchor
                      # off the integer pixel, so the graph it emits
                      # is different: it must key the cache.
                      "FE_SUBPIXEL_GABOR_ANCHOR",
                      # [MISSION 5 / STAGE 3] the keypoint layer adds
                      # nodes of new lens types: the graph differs, so
                      # the cache key must move with it.
                      "FE_KEYPOINTS",
                      "FE_L6_ADDRESS",
                      "FE_SOFT_CHANNEL_GATE", "FE_SOFT_L3_L4_GATE",
                      "FE_VECTOR_ADDRESS",
                      # [PLACEMENT] the payload/scorer/gate flags change what
                      # the graph carries, so they MUST enter the digest or a
                      # graph built dark could be served to a lit run.
                      "PLACEMENT_PAYLOAD_ENABLED",
                      "PLACEMENT_SCORER_ENABLED",
                      "PLACEMENT_GATE_ENABLED",
                      "PLACEMENT_WEIGHT",
                      "PLACEMENT_TOLERANCE",
                      "PLACEMENT_MAX_NEIGHBOUR_CREDIT",
                      "PLACEMENT_SUPPORT_SIGMA",
                      # [MISSION 8] the place layer changes both the node KEY
                      # and the place a segment carries (657 -> 913 nodes on
                      # DEV-5), and it was NOT in this tuple.  Measured cost of
                      # the omission: a step-5 run with the flags OFF was served
                      # the flags-ON graphs -- identical node and edge counts and
                      # 0.0 s of build time -- so a dark run could read a lit
                      # graph.  It must key the cache like every other switch.
                      "FE_PLACE_LAYER",
                      # [MISSION 9] the deployed matcher switches.  They are not
                      # graph switches, but a MATCHER-RESULT cache must never be
                      # served across them either, and this tuple is the one
                      # digest every such key folds in.
                      "PLACEMENT_MATCHER_ENABLED",
                      "PLACEMENT_MATCHER_PRESENCE",
                      "PLACEMENT_MATCHER_STRICT",
                      "PLACEMENT_SPACING_TOL",
                      "PLACEMENT_SPACING_RADIUS",
                      # [MISSION 10 / step 4b] changes the SHAPE of the placement
                      # term, so a matcher-result cache must never survive it.
                      "PLACEMENT_PAIR_NORMALISED",
                      # [MISSION 12 / step 2] the evidence's normalisation and its
                      # minimum judged count change the SHAPE of the term, so a
                      # graph or matcher cache must never survive a change of them.
                      "PLACEMENT_E_NORMALISED",
                      "PLACEMENT_E_MIN_JUDGED",
                      # [MISSION 12 / step 3] the frame source changes which nodes
                      # carry payload edges, so the graph the payload builder reads
                      # is not the same graph under a different source.
                      "PLACEMENT_FRAME_KEYPOINT",
                      # [MISSION 13 / step 1] the fallback source and the sub-pixel
                      # sampling move the frame of a node, hence its payload edges.
                      "PLACEMENT_FRAME_FALLBACK",
                      "PLACEMENT_FRAME_SUBPIXEL",
                      "PLACEMENT_FRAME_KEYPOINT_SIGMA",
                      # [MISSION 11 / step 1] the pair score itself.  A cached
                      # match result must never survive a change of the score's
                      # shape or of its one fitted weight.
                      "PLACEMENT_SCORE_EVIDENCE",
                      "PLACEMENT_SCORE_SHRINK",
                      "PLACEMENT_SCORE_WEIGHT",
                      # the frame provider under the payloads (M11 step 5)
                      "PLACEMENT_FRAME_MULTISCALE",
                      # [MISSION 14 / AUDIT] THE PAYLOAD BUILDER'S OWN SWITCHES.
                      # `matching/placement_edges.build_edges` reads all six
                      # through `_param(name, default)`; they were declared
                      # nowhere, so they could not be set by a run config AND
                      # did not key the cache -- a graph built with one value
                      # would have been served to a run with another, which is
                      # the same defect Mission 8 fixed for FE_PLACE_LAYER.
                      # `PLACEMENT_COLLAPSE_PLACES` changes WHICH NODES are
                      # endpoints, so this is a graph-level switch, not a
                      # matcher switch.
                      "PLACEMENT_COLLAPSE_PLACES",
                      "PLACEMENT_PLACE_GRID_PX",
                      "PLACEMENT_ENDPOINT_LENSES",
                      "PLACEMENT_EXCLUDE_LENSES",
                      "PLACEMENT_RIDGE_ACROSS_ONLY",
                      "PLACEMENT_RIDGE_ACROSS_MIN",
                      # the five numeric settings of the two soft-gate switches
                      # that are ALREADY in this tuple: turning a gate on/off
                      # keyed the cache, moving its threshold did not.
                      "FE_SOFT_GATE_PERCENTILE",
                      "FE_SOFT_GATE_BAND",
                      "FE_SOFT_GATE_NOISE_FLOOR",
                      "FE_SOFT_GATE_CENTRE_SHIFT",
                      "FE_SOFT_GATE_EDGE_WEIGHT",
                      # [M37 / 2b] the graded populations the orientation, texture and
                      # colour lenses now carry change what a signature COMPARES like, so
                      # the binder groups differently and the graph differs.  A cached graph
                      # must never be served across the switch: measured, the ON run was
                      # served the OFF graphs (identical similarities, 1.3 s against 15.8 s)
                      # until this name was here.
                      "PLACEMENT_GRADED_POPULATIONS",
    # [M64-C / C0] CACHE-KEY COMPLETENESS.  The five arm flags below (and the
    # other run-time toggles the C0 scan found) are read on the graph-build
    # path via `getattr(P, "NAME", default)`, so `PERCEPT_SET`/`run_config`
    # can flip them WITHOUT a source edit.  The source digest does NOT move
    # when a run-time override changes a value, so each such name MUST be in
    # this tuple or the graph cache key stays fixed and a cached graph built
    # under one value is served under another -- the F5 defect that made the
    # clique (and every arm) unmeasurable.  The five arm flags are the F5
    # defect; the rest are the other `getattr` toggles the C0 scan found on
    # the graph-build closure.  (Fixed source constants read as `P.NAME` are
    # NOT here -- changing one needs a source edit, which the source digest
    # already covers; they are on the test's exemption list instead.)
    "ORIENTATION_ELONG_ABSENT_EMIT",
    "CHROMATIC_OPPONENT_LINEARIZED",
    "CHROMATIC_COMBINED_SIMPLE_RETAINED",
    "CHROMATIC_WINNER_SYMMETRIC",
    "DENSE_FIELD_CHROMA_EMIT",
    "ACTIVATION_EMISSION_ENABLED",
    "BINOCULAR_DISPARITY_FROM_Z",
    "BOUNDARY_COMPLEXITY_PARTICIPATION",
    "BO_CALIBRATION_INTERCEPT",
    "BO_CALIBRATION_SLOPE",
    "BO_COLOR_WEIGHT",
    "BO_CUE_SCALE",
    "BO_CURVATURE_WEIGHT",
    "BO_FRAGMENT_OWNERSHIP_ENABLED",
    "BO_GRAVITY_SCALE",
    "BO_GRAVITY_WEIGHT",
    "BO_RICHNESS_FALLBACK",
    "BO_SIGNED_EDGE_ENABLED",
    "BO_SURROUND_PROBES",
    "BO_TEXTURE_BIN_MAX",
    "BO_TEXTURE_WEIGHT",
    "CHAIN_ANCHOR_OFFSET",
    "COCIRCULAR_MAX_PATH_ANGLE",
    "CONTACT_R_MED_BOOTSTRAP",
    "CONTENT_CELL_ENERGY_FLOOR",
    "CONTENT_CELL_ENERGY_FRAC",
    "CONTENT_KEYPOINT_SEP_PX",
    "CONTENT_NODE_MAX_PER_KIND",
    "CONTENT_WINDOW_ENERGY_FRAC",
    "CONTENT_WINDOW_MAX_PX",
    "CONTOUR_COS_POWER",
    "CONTOUR_LANDMARK_KNN_K",
    "CONTOUR_MAX_SEEDS",
    "CONTOUR_MAX_TRACING_STEPS",
    "CONTOUR_MIN_LENGTH",
    "CONTOUR_SEQ_LEVELS",
    "CONTOUR_SIGMA_DIST",
    "CONTOUR_SIGMA_THETA",
    "CONTOUR_STRENGTH_THRESHOLD",
    "CORNER_ANCHOR_OFFSET",
    "CURVE_COMPLEX_PARALLEL_TOL_RAD",
    "EDGE_CROSS_FAMILY_PRIOR",
    "EDGE_LOOKUP_KEY_IS_NOT_A_MEASURED_AXIS",
    "EDGE_MIX_GAMMA",
    "EDGE_MIX_MAX_MODES",
    "EDGE_MIX_MERGE_TOL",
    "EDGE_POPULATION_CODING_ENABLED",
    "EDGE_SPECIFICITY_CAP_SAME_SCHEMA",
    "EDGE_TAXONOMY_V2",
    #: [M64 / PHASE 2.3] the cross-scale identity edge channel: it emits
    #: EDGE_CROSS_SCALE_IDENTITY edges, so the graph differs and the cache key moves.
    "EDGE_CROSS_SCALE_IDENTITY_ENABLED",
    #: [M64 / PHASE 2.3] RECURRENT_GROUPING_ENABLED was read on the build path
    #: (orchestration/pipeline.py) but declared nowhere in this key, so a cached
    #: graph could be served across a flip of it.  It changes the recurrent
    #: grouping the graph carries, so the cache key must move with it.
    "RECURRENT_GROUPING_ENABLED",
    #: [M64 / STEP 0B] RECURRENT_GROUPING_STEPS is read on the build path
    #: (`build_graph` advances `n_steps` to it when a caller leaves `n_steps=1`
    #: and recurrent grouping is on).  A `PERCEPT_SET` flip of it changes the
    #: emitted graph, so it must key the cache; the c0 completeness scan flagged
    #: the missing name.  Default 4 with RECURRENT_GROUPING_ENABLED False leaves
    #: the shipped one-presentation graph unchanged (bit-identical).
    "RECURRENT_GROUPING_STEPS",
    #: [M64 / PHASE 2R.3b] the surface-grouping edge producer re-runs POST-TIER-3
    #: (after SurfaceLens detections are bound).  It changes the graph's edges,
    #: so the cache key moves with it.
    "EDGE_SURFACE_GROUPING_POST_TIER3",
    "EDGE_UNMEASURED_IS_NOT_EVIDENCE",
    "EDGE_UNPARAMETERISED_STRUCTURAL_MATCH",
    "FE_SOFT_GATE_REACH_PX",
    "FIELD_DIVISIVE_THETA_SELECTIVE",
    "FRONT_END_REF_DIAGONAL_PX",
    "GABOR_N_SF",
    "GABOR_N_THETA",
    "INTERIOR_EDGE_NOISE_K",
    "INTERIOR_EDGE_SCALE_PCT",
    "JUNCTION_FAMILY_SPLIT",
    "JUNCTION_MAX_GAP",
    "KAPPA_CONTOUR_CONTINUITY",
    "KAPPA_JUNCTION_RADIUS",
    "L4_CORNER_DEDUP_PX",
    "L4_CORNER_TURN_DEG",
    "LENS_POOL_NORMALIZE",
    "LENS_POOL_PRIOR_MASS",
    "MATCHER_POP_DIST_AGG",
    "MATCHER_POP_DIST_COVERAGE_FLOOR",
    "MATCHER_USE_POPULATION_DISTANCE",
    "MAX_M_PREV_SIZE",
    "ORIENTATION_RICH_MARGINAL_BINS",
    "ORIENTATION_SPINE_EXTRA",
    "ORIENTATION_SPINE_WIRED",
    "PEAK_ANCHOR_BASE",
    "PLACE_LAYER_LENSES",
    "POP_ORIENTATION_SIGMA_BINS",
    "SPINE_IDENTITY_UNIFIED",
    "TARJAN_CADENCE",
    "TEXTURE_CALIBRATION",
    "TEXTURE_MIN_WINDOW",
    "T_JUNCTION_MAX_GAP",
    "V2_MAX_CANDIDATES_PER_CATEGORY",
    "VECTOR_ADDRESS_DIM",
    "VECTOR_ADDRESS_MAX_K",
    "VECTOR_ADDRESS_SELF_WEIGHT",
    "W_SEQ")

_log = logging.getLogger("eth80_frontend")


@dataclass
class ImageGraph:
    """One image's graph, in the exact types the matcher consumes."""

    name: str
    #: the pipeline's situation window (core.graph_types.Subgraph)
    subgraph: Any
    #: node id -> (lens_type, TypedSignature)   (the SignatureProvider view)
    sigs: Dict[int, Tuple[str, Any]]
    #: node id -> observation anchor it was first bound from
    node_anchor: Dict[int, Any]
    #: [v2.2] node id -> (x, y) position recorded for EVERY graph node
    #: (including higher-tier detections that have no `anchor_of_node` entry).
    #: Read-only side-car: never mutates `subgraph.anchor_of_node`.
    node_positions: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    #: per-lens detection counts: raw V1, after surround suppression, higher
    det_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    #: binder channel diagnostics (candidates / emitted / dropped per type)
    binder_diag: Dict[str, Dict[str, int]] = field(default_factory=dict)
    #: the lenses of the higher tier that were skipped (empty declared input)
    skipped_lenses: List[str] = field(default_factory=list)
    #: number of T-junction sites the observation handed to the binder
    n_t_junctions: int = 0
    #: raw CO_LOCATED writer measurements (audit A); see ``build_graph``
    co_located_raw: List[Dict[str, Any]] = field(default_factory=list)
    #: (lens, anchor, z, Detection.scale) of every V1 detection handed to the
    #: binder -- the two Detection fields the CO_LOCATED writer reads
    v1_dets: List[Tuple[str, Any, float, Any]] = field(default_factory=list)
    seconds: float = 0.0


# --------------------------------------------------------------------------
# cache key
# --------------------------------------------------------------------------

#: switch suffix -> digest.  Keyed by that suffix, not by a single value: `run_config` changes the switches between two runs in ONE
#: process, and a one-slot memo would hand the second arm the first arm's key.
_SOURCE_DIGEST: Dict[str, str] = {}


def switch_suffix() -> str:
    """The part of the cache key that is NOT the source bytes: the values of
    `_FRONTEND_SWITCHES` and the run's `PERCEPT_SET` override."""
    import parameters as _P

    import _bootstrap
    return "".join("%s=%r;" % (n, getattr(_P, n, "<missing>"))
                   for n in _FRONTEND_SWITCHES) + "set=" + _bootstrap.switch_overrides_key()


def frontend_source_digest() -> str:
    """sha256 over every front-end source file (path + bytes) AND the
    parameters the front end behaves under.

    [T1 FIX] The bytes were never enough: `run_config` sets
    `parameters.GRAPH_STAGE6_RELATIONS` (and its two siblings) at run time,
    inside the process, so the source tree is byte-identical while the graph
    the front end emits is not.  The digest therefore also folds in the
    declared value of every parameter in `_FRONTEND_SWITCHES`, plus any
    `PERCEPT_SET` override, so a graph built under one set can never be served
    under another.  (Measured before the fix: the stage-6 arm re-used the
    stage-5 graphs -- T1 reported 0 of 75 predictions moved and identical
    edge counts for both arms.  After it: apple's reference has 1,297 edges
    with the switches off and 4,379 with them on.)
    """
    _key = switch_suffix()
    if _key in _SOURCE_DIGEST:
        return _SOURCE_DIGEST[_key]
    h = hashlib.sha256()
    paths: List[str] = []
    for d in _FRONTEND_SOURCE_DIRS:
        for base, _dirs, files in os.walk(os.path.join(ROOT, d)):
            for f in files:
                if f.endswith(".py"):
                    paths.append(os.path.join(base, f))
    paths.extend(os.path.join(ROOT, f) for f in _FRONTEND_SOURCE_FILES)
    for p in sorted(paths):
        h.update(os.path.relpath(p, ROOT).replace(os.sep, "/").encode())
        with open(p, "rb") as fh:
            h.update(hashlib.sha256(fh.read()).digest())
    h.update(_key.encode())
    _SOURCE_DIGEST[_key] = h.hexdigest()
    return _SOURCE_DIGEST[_key]


def digest_with_switches(source_digest: str) -> str:
    """A source-only digest re-keyed under the CURRENT switch values.

    Used only to find cache entries written when the digest was the bytes
    alone (`diagnostics/_cache_carry.py`): it turns an old key into the key
    the same graphs would get today.  Not part of any measurement.
    """
    h = hashlib.sha256((source_digest + "|" + switch_suffix()).encode())
    return h.hexdigest()


# --------------------------------------------------------------------------
# the front end
# --------------------------------------------------------------------------

class _PipelineHost:
    """The attributes ``Pipeline._run_higher_lens`` reads from ``self``.

    Built exactly as ``Pipeline.__init__`` builds them (same classes, no
    arguments).  Nothing else of the pipeline is constructed.
    """

    def __init__(self, cg):
        import orchestration.pipeline as pl
        from lenses.base import PolarityLens
        from lenses.chain_lens import ChainLens
        from lenses.corner_lens import CornerLens
        from lenses.peak_lens import PeakLens

        self.concept_graph = cg
        self.providers = pl.PipelineProviders(cg)
        self.border_ownership_lens = pl.BorderOwnershipLens()
        self.surface_lens = pl.SurfaceLens()
        self.contour_lens = pl.ContourLens()
        self.junction_lens = pl.JunctionLens()
        self.peak_lens = PeakLens()
        self.chain_lens = ChainLens()
        self.corner_lens = CornerLens()
        self.illusory_contour_lens = pl.IllusoryContourLens()
        self.curve_complex_lens = pl.CurveComplexLens()
        self.region_shape_lens = pl.RegionShapeLens()
        self.polarity_lens = PolarityLens()
        self.endstopped_lens = pl.EndStoppedLens()
        self.texture_boundary_lens = pl.TextureBoundaryLens()


def _channel_snapshot(binder) -> Dict[str, Any]:
    """Per edge channel: the homeostatic state and the running counters."""
    d = binder.get_diagnostics()
    out = {}
    for et, st in d["channels"].items():
        name = getattr(et, "name", str(et))
        out[name] = {
            "theta": float(st["theta"]), "r_bar": float(st["r_bar"]),
            "candidates": int(d["candidates_by_type"].get(name, 0)),
            "emitted": int(d["emitted_by_type"].get(name, 0)),
        }
    return out


def _load_rgb(path: str) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def build_graph(image: np.ndarray, name: str = "",
                record_co_located: bool = True, *,
                n_steps: int = 1,
                trace: Optional[Dict[str, Any]] = None) -> ImageGraph:
    """Run steps 1-6 of the module docstring on one uint8 RGB image.

    ``n_steps`` [STAGE 6 / 0a] THE MULTI-STEP ROUTE.  With ``n_steps = N > 1``
    the SAME image is presented N times (t = 0 .. N-1) to ONE ConceptGraph /
    Binder / SensoryFloor / SettleLoop.  Between presentations the two calls
    that close a step in ``Pipeline.step`` run in the pipeline's order:
    ``ConceptGraph.step_28_update_edges`` (the weight EMA) and
    ``Binder.finalize_step``.  The graph read out is the LAST presentation's
    window, exactly as the single-step route reads its one step.
    ``n_steps = 1`` is the single-step route, unchanged.

    ``trace``: a dict the caller owns; filled with the last step's working
    objects (observation, concept graph, binder, detections, the position
    maps, node ids) and ``channels_by_step``, the binder's per-channel state
    after each presentation.  Diagnostics only.

    ``record_co_located`` wraps (does not replace) the binder's edge-params
    constructor for the duration of the call, to capture the CONTINUOUS values
    the CO_LOCATED writer hands it -- the instrument audit A reads.  The
    wrapper forwards its arguments untouched and returns the original result.
    """
    import parameters as P
    import orchestration.binder as binder_mod
    import orchestration.pipeline as pl
    from concept_graph import ConceptGraph
    from core.hashing import _detection_sort_key
    from dynamics.settle import SettleLoop
    from lenses.derived_common import (LENS_DECLARATION_BY_NAME,
                                       declared_lens_order, junction_alias,
                                       missing_inputs_runs_empty)
    from orchestration.binder import Binder
    from perception.floor import SensoryFloor
    from perception.observation_2d import Observation2D

    t_start = time.time()
    n_steps = max(1, int(n_steps))
    # [M64 / PHASE 2R.3c] ADVANCE THE STEP COUNT FOR RECURRENT GROUPING.  The
    # contour gain is ONE STEP LAGGED, so the default single presentation
    # (`n_steps = 1`) cannot settle it.  When `RECURRENT_GROUPING_ENABLED` is
    # True and the caller left `n_steps` at its 1-step default, advance to the
    # configured settling count so the recurrent grouping actually settles.
    # `RECURRENT_GROUPING_ENABLED = False` (or an explicit `n_steps > 1`) is
    # left untouched, so the OFF path and any caller-chosen multi-step count
    # stay bit-identical.
    if n_steps == 1 and bool(getattr(P, "RECURRENT_GROUPING_ENABLED", False)):
        _rg_steps = int(getattr(P, "RECURRENT_GROUPING_STEPS", 4))
        if _rg_steps > 1:
            n_steps = _rg_steps
    t = 0
    cg = ConceptGraph()
    binder = Binder(cg)
    floor = SensoryFloor()
    host = _PipelineHost(cg)

    co_raw: List[Dict[str, Any]] = []
    orig_edge_params = binder_mod._edge_params

    def _recording_edge_params(class_name, values, *a, **kw):
        ep = orig_edge_params(class_name, values, *a, **kw)
        if class_name == "EDGE_CO_LOCATED":
            co_raw.append({
                "scale_ratio": values.get("scale_ratio"),
                "salience_ratio": values.get("salience_ratio"),
                "bins": tuple(ep.quantized),
            })
        return ep

    if record_co_located:
        binder_mod._edge_params = _recording_edge_params
    try:
        # 1. observation (the same image at every presentation)
        obs = Observation2D.from_image(image, rich=False)
        # one settle loop for the whole run, as Pipeline keeps one
        loop = SettleLoop(sensory_floor=floor, binder=binder,
                          self_binders=None, derived=None, cg=cg)
        channels_by_step: List[Dict[str, Any]] = []
        for t in range(n_steps):
            v4_emitted = False
            if t > 0:
                # [STAGE 6 / 0a] close the previous presentation in
                # Pipeline.step's order: the weight EMA, then the binder.
                channels_by_step.append(_channel_snapshot(binder))
                cg.step_28_update_edges(None, t - 1)
                binder.finalize_step()
            binder.note_step_begin(t)
            # 2. V1 lens tier through the settle route (Pipeline.step,
            #    "Step 2", raw-image branch; Pipeline._settle_loop_step).
            #    `_ap` is the caller-owned map the GABOR runner writes its
            #    tuple anchors into.
            _ap = pl.Pipeline._derive_anchor_positions(None, obs)
            _es = pl.Pipeline._derive_extraction_scale(None, obs)
            D_raw, _derived, _S_t, s_t, _T_prev = loop.step(
                t, obs, None, None, set(),
                anchor_positions=_ap, extraction_scale=_es)
            _lens_positions = _ap

            anchor_positions = pl.Pipeline._derive_anchor_positions(None, obs)
            binder_positions = dict(anchor_positions)
            if _lens_positions:
                binder_positions.update(_lens_positions)
            t_junctions = obs.get_t_junctions()
            extraction_scale = pl.Pipeline._derive_extraction_scale(None, obs)
            modality = pl.observation_modality(obs)

            # 3. surround suppression
            D_v1: FrozenSet = frozenset(D_raw)
            if P.HIGHER_LENS_ENABLED:
                D_v1 = pl.surround_suppress(
                    frozenset(D_raw), anchor_positions, modality,
                    extraction_scale)
            D_bind = set(D_v1)

            # [MISSION 6 / STEP 2] THE TRUE-KEYPOINT PLACES.
            #
            # The layer is added AFTER surround suppression, so it cannot
            # be thinned by a rule written for the tiling lenses, and each
            # detection hands the binder both its own sub-pixel position and
            # its signature.  Dark by default: with FE_KEYPOINTS off nothing
            # below runs and the graph is bit-identical by construction.
            if bool(getattr(P, "FE_KEYPOINTS", False)):
                from lenses.keypoints import as_detections as _kp_dets
                _kpd, _kpp = _kp_dets(obs.image_u8 if hasattr(obs, "image_u8")
                                      else image, t=t)
                D_bind |= set(_kpd)
                binder_positions.update(_kpp)

            # 4. binder
            binder.step(
                t, frozenset(D_bind),
                anchor_positions=(binder_positions if binder_positions else None),
                anchor_velocities=None,
                t_junctions=t_junctions,
                extraction_scale=extraction_scale,
                structural_anchors=obs.get_structural_anchors(),
                surface_anchors=obs.get_surface_anchors(),
                contour_surface_contacts=obs.get_contour_surface_contacts(),
            )

            # 5. higher lens tier (transcription of Pipeline.step's tier loop)
            tier_dets: Dict[str, List[Any]] = {}
            skipped: List[str] = []
            if P.HIGHER_LENS_ENABLED:
                by_k: Dict[str, List[Any]] = defaultdict(list)
                for d in sorted(D_bind, key=_detection_sort_key):
                    by_k[d.k].append(d)
                sig_provider = getattr(floor, "signature_provider", None)
                lens_dets: List[Any] = []
                for lens_name in declared_lens_order():
                    decl = LENS_DECLARATION_BY_NAME[lens_name]
                    if decl.missing_inputs(by_k):
                        skipped.append(lens_name)
                        tier_dets[lens_name] = []
                        continue
                    out = pl.Pipeline._run_higher_lens(
                        host, lens_name, t, cg, sig_provider,
                        (binder_positions
                         if (lens_name == "Junction"
                             or (lens_name == "Contour" and P.CONTOUR_SPINE_MAP))
                         else anchor_positions),
                        by_k, extraction_scale, obs)
                    out = (out if not pl._HIGHER_LENS_OUTPUT_SORTED[lens_name]
                           else sorted(out, key=_detection_sort_key))
                    tier_dets[lens_name] = out
                    # [M60 / PART 2b] The POST-RUN half of the gate.  The
                    # declared-input check above cannot see a lens that ran on
                    # a populated kind and then discarded everything inside --
                    # which is exactly what Contour and Junction did while the
                    # mission believed only CurveComplex was skipped.  A lens
                    # that consumed input and emitted nothing is named here.
                    _ran_empty = missing_inputs_runs_empty(
                        {k: by_k.get(k, []) for k in decl.reads}, len(out))
                    if _ran_empty is not None:
                        skipped.append("%s:RAN_EMPTY" % lens_name)
                    if lens_name != "CurveComplex":
                        if lens_name == "Junction":
                            for d in out:
                                if d.k != "Junction":
                                    by_k[d.k].append(d)
                            by_k["Junction"].extend(junction_alias(out))
                        else:
                            for d in out:
                                by_k[d.k].append(d)
                    if lens_name in ("EndStopped", "RegionShape", "Polarity",
                                     "TextureBoundary"):
                        lens_dets.extend(out)
                    # [T4/PART0 root-cause fix] The lens tier's positions are
                    # written into `anchor_positions` by each _run_higher_lens
                    # call above. They must be merged into the binder's step
                    # map BEFORE any bind_intra_step mints a node, otherwise
                    # _remember_node_position finds nothing for tier-lens nodes
                    # (CONTOUR_PEAK, PEAK_CHAIN, EndStopped, ...) and they get
                    # zero positions -- the matcher then sees no geometry for
                    # them. Merging here, once per iteration, is idempotent
                    # (the binder's own entries always win) and complete.
                    binder.note_tier_positions(anchor_positions)
                    # --- the bind choreography, per lens ---
                    if lens_name in ("BorderOwnership", "Surface"):
                        binder.bind_intra_step(t, frozenset(out))
                    elif lens_name == "Corner":
                        binder.bind_intra_step(t, frozenset(
                            list(tier_dets.get("Contour", []))
                            + list(tier_dets.get("Junction", []))
                            + list(tier_dets.get("Peak", []))
                            + list(tier_dets.get("Chain", []))
                            + list(out)))
                    elif lens_name == "TextureBoundary":
                        binder.bind_intra_step(t, frozenset(lens_dets))
                    elif lens_name == "IllusoryContour":
                        for d in out:
                            inds = [r for r in d.rho
                                    if r[0] in ("inducer_1", "inducer_2")]
                            pts = [anchor_positions.get(r[1]) for r in inds]
                            pts = [p for p in pts if p]
                            if len(pts) == 2:
                                anchor_positions[d.alpha] = (
                                    (pts[0][0] + pts[1][0]) / 2.0,
                                    (pts[0][1] + pts[1][1]) / 2.0,
                                    0.0)
                        binder.bind_intra_step(t, frozenset(out))
                        binder.bind_intra_step(t, frozenset(
                            list(tier_dets.get("Contour", []))
                            + list(tier_dets.get("Junction", []))
                            + list(tier_dets.get("Peak", []))
                            + list(tier_dets.get("Chain", []))
                            + list(tier_dets.get("Corner", []))
                            + list(out)))
                        # [STAGE 6 / direction 1] as Pipeline.step: the tier
                        # registered positions after the binder's map was
                        # copied
                        binder.note_tier_positions(anchor_positions)
                        binder.emit_pending_edges("v2")
                    elif lens_name == "CurveComplex":
                        binder.bind_intra_step(t, frozenset(out))
                        binder.note_tier_positions(anchor_positions)
                        binder.emit_pending_edges("v4")
                        v4_emitted = True
        if not v4_emitted:
            binder.emit_pending_edges("v4")

        # D_bind_all, in the pipeline's fixed union order
        D_v2 = (list(tier_dets.get("Contour", []))
                + list(tier_dets.get("Junction", []))
                + list(tier_dets.get("Peak", []))
                + list(tier_dets.get("Chain", []))
                + list(tier_dets.get("Corner", []))
                + list(tier_dets.get("IllusoryContour", [])))
        D_v4 = (list(tier_dets.get("CurveComplex", []))
                + list(tier_dets.get("EndStopped", []))
                + list(tier_dets.get("RegionShape", []))
                + list(tier_dets.get("Polarity", []))
                + list(tier_dets.get("TextureBoundary", []))
                + list(tier_dets.get("ColorBoundary", [])))
        D_bind_all = (set(D_bind)
                      .union(tier_dets.get("BorderOwnership", []))
                      .union(tier_dets.get("Surface", []))
                      .union(D_v2).union(D_v4))

        # 6. the pipeline's situation window
        index = pl.StatePatternIndex(cg)
        index.record(s_t, {d for d in D_bind_all
                           if d.k != pl.ACTION_LENS_NAME})
        subgraph = index(s_t)
        diag = binder.get_diagnostics()
        channels_by_step.append(_channel_snapshot(binder))
        # [v2.2 fix] keep only LIVE subgraph nodes, exactly like node_anchor
        # above; a pruned/stale ConceptGraph node must not leak into M70.
        node_positions = {int(n): p
                          for n, p in cg.pattern_node_position_map().items()
                          if n in subgraph.nodes}
        # [v2.2 BUG FIX] The ConceptGraph position registry only holds nodes
        # whose minting detection carried its own measured place
        # (`Detection._place_pos`, keypoint/place lenses under
        # FE_PLACE_LAYER) -- `Binder._remember_node_position` skips every
        # other lens type, so the higher-tier classes the side-car exists FOR
        # (BORDER_OWNERSHIP, ENDSTOPPED, JUNCTION, CORNER, CONTOUR_PEAK,
        # SURFACE_PATCH, COLOR_BOUNDARY, ...) were absent and
        # `placemap._sidecar_positions` returned an empty set on real images
        # (BOUNDARY slots 25/26/28/29/30 read constant 0.0).
        #
        # Fill the missing LIVE nodes from THIS step's own position maps via
        # the node -> anchor registry (`cg.pattern_node_anchor_map()`): the
        # same lookup `Binder._remember_node_position` performs, resolved
        # here in a read-only side-car.  `subgraph.anchor_of_node` and Stage
        # 4/5 outputs are never touched; first source wins, like the registry.
        if len(node_positions) < len(subgraph.nodes):
            _node_anchor = cg.pattern_node_anchor_map()
            _anchor_maps = (dict(binder._step_anchor_positions or {}),
                            anchor_positions, binder_positions)
            for _n in subgraph.nodes:
                if int(_n) in node_positions:
                    continue
                _a = _node_anchor.get(_n)
                if _a is None:
                    continue
                for _m in _anchor_maps:
                    _p = _m.get(_a)
                    if _p is not None and len(_p) >= 2:
                        node_positions[int(_n)] = (float(_p[0]), float(_p[1]))
                        break
        if trace is not None:
            trace.update({
                "obs": obs, "cg": cg, "binder": binder, "t": t,
                "extraction_scale": extraction_scale,
                "anchor_positions": anchor_positions,
                "binder_positions": binder_positions,
                "step_positions": dict(binder._step_anchor_positions or {}),
                "node_positions": node_positions,
                "D_v1": D_v1, "tier_dets": tier_dets,
                "v1_node_ids": dict(binder._v1_node_ids),
                "higher_node_ids": dict(binder._higher_node_ids),
                "skipped": list(skipped),
                "channels_by_step": channels_by_step,
            })
        binder.finalize_step()
    finally:
        binder_mod._edge_params = orig_edge_params

    provider = pl.make_signature_provider(cg)
    sigs: Dict[int, Tuple[str, Any]] = {}
    for nid in sorted(subgraph.nodes):
        info = provider(nid)
        if info is not None:
            sigs[nid] = info
    anchor_map = cg.pattern_node_anchor_map()

    counts: Dict[str, Dict[str, int]] = {
        "v1_raw": dict(Counter(d.k for d in D_raw)),
        "v1_kept": dict(Counter(d.k for d in D_v1)),
        "higher": {k: len(v) for k, v in tier_dets.items()},
    }
    binder_diag = {
        key: {str(k): int(v) for k, v in diag.get(key, {}).items() if v}
        for key in ("candidates_by_type", "emitted_by_type",
                    "dropped_below_threshold", "candidate_cap_hits",
                    "stage6_attachment")
        if key != "stage6_attachment" or diag.get(key)
    }
    return ImageGraph(
        name=name,
        subgraph=subgraph,
        sigs=sigs,
        node_anchor={n: anchor_map.get(n) for n in subgraph.nodes
                     if n in anchor_map},
        node_positions=node_positions,
        det_counts=counts,
        binder_diag=binder_diag,
        skipped_lenses=skipped,
        n_t_junctions=len(t_junctions or ()),
        co_located_raw=co_raw,
        v1_dets=sorted(((d.k, d.alpha, float(d.z), d.scale) for d in D_v1),
                       key=repr),
        seconds=time.time() - t_start,
    )


# --------------------------------------------------------------------------
# cached access
# --------------------------------------------------------------------------

def image_path(cls: str, rel: str) -> str:
    return os.path.join(DATA_DIR, cls, os.path.basename(rel))


def graph_for(cls: str, rel: str, *, use_cache: bool = True,
              n_steps: Optional[int] = None) -> ImageGraph:
    """Cached ``build_graph`` for one split entry (class, repo-relative path).

    ``n_steps`` > 1 selects the multi-step route (see ``build_graph``); None
    reads ``PERCEPT_STEPS`` from the environment (default 1), so every script
    that does not pass it follows the run's route.  The route and the run's
    switch overrides (``PERCEPT_SET``, see ``_bootstrap``) are part of the
    cache key.
    """
    path = image_path(cls, rel)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "%s is missing -- run `python diagnostics/eth80_fetch.py`" % path)
    with open(path, "rb") as fh:
        img_digest = hashlib.sha256(fh.read()).hexdigest()
    if n_steps is None:
        n_steps = int(os.environ.get("PERCEPT_STEPS", "1") or 1)
    n_steps = max(1, int(n_steps))
    route = "" if n_steps == 1 else "|steps=%d" % n_steps
    _ov = _bootstrap.switch_overrides_key()
    if _ov:
        route += "|set=" + _ov
    key = hashlib.sha256(
        (frontend_source_digest() + "|" + img_digest + route).encode()
    ).hexdigest()
    cache_file = os.path.join(CACHE_DIR, key[:2], key + ".pkl")
    if use_cache and os.path.isfile(cache_file):
        with open(cache_file, "rb") as fh:
            return pickle.load(fh)
    g = build_graph(_load_rgb(path), name=os.path.basename(rel),
                    n_steps=n_steps)
    if use_cache:
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        tmp = cache_file + ".tmp%d" % os.getpid()
        with open(tmp, "wb") as fh:
            pickle.dump(g, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, cache_file)
    return g


def _warm(args) -> Tuple[str, float]:
    cls, rel = args[0], args[1]
    g = graph_for(cls, rel, n_steps=(args[2] if len(args) > 2 else None))
    return g.name, g.seconds


def warm_cache(entries, workers: int = 2, verbose: bool = True,
               n_steps: Optional[int] = None) -> None:
    """Build every missing graph (process pool; the front end is CPU bound)."""
    import multiprocessing as mp

    entries = [(c, r, n_steps) for c, r in entries]
    t0 = time.time()
    if workers <= 1:
        for i, e in enumerate(entries):
            _warm(e)
            if verbose and (i + 1) % 10 == 0:
                print("  front end %d/%d  (%.0fs)" % (
                    i + 1, len(entries), time.time() - t0), flush=True)
        return
    with mp.get_context("fork").Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(_warm, entries, chunksize=1)):
            if verbose and (i + 1) % 10 == 0:
                print("  front end %d/%d  (%.0fs)" % (
                    i + 1, len(entries), time.time() - t0), flush=True)


def main(argv=None) -> int:
    import argparse

    from eth80_split import load_split

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--which", default="eval",
                    choices=("refs", "eval", "heldout", "all"))
    ap.add_argument("--steps", type=int, default=None,
                    help="presentations per image (default: PERCEPT_STEPS or 1)")
    a = ap.parse_args(argv)
    split = load_split()
    entries = list(split["references"].items())
    if a.which in ("eval", "all"):
        entries += [(c, p) for c, ps in split["eval"].items() for p in ps]
    if a.which in ("heldout", "all"):
        entries += [(c, p) for c, ps in split["heldout"].items() for p in ps]
    print("front-end source digest", frontend_source_digest()[:16])
    warm_cache(entries, workers=a.workers, n_steps=a.steps)
    print("done: %d graphs (steps: %s; overrides: %s)" % (
        len(entries), a.steps or os.environ.get("PERCEPT_STEPS", "1"),
        _bootstrap.switch_overrides_key() or "none"))
    return 0


if __name__ == "__main__":
    # Re-enter through the importable module so ImageGraph pickles as
    # `eth80_frontend.ImageGraph`, not `__main__.ImageGraph`.
    import eth80_frontend as _self

    raise SystemExit(_self.main())
