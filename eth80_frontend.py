"""ETH-80 corpus access and cache identity for the shared image graph builder."""
from __future__ import annotations

import _bootstrap  # noqa: F401  (must be first)

import hashlib
import os
import pickle
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from _bootstrap import CACHE_DIR, DATA_DIR, ROOT
from graph.build import ImageGraph, build_graph

# Cache identity for the graph writer, not the historical recognition stack.
_FRONTEND_SOURCE_DIRS = ("perception", "lenses", "parameters", "core", "graph", "dynamics")
_FRONTEND_SOURCE_FILES = ("orchestration/binder.py", "concept_graph.py",
                          "eth80_frontend.py", "_bootstrap.py")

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
    "MATCH_NEIGHBOR_BIN_CREDIT",
    "MATCH_POPULATION_EMD",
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


def frontend_sources(root: str) -> List[str]:
    """List source files covered by the graph cache, in stable order."""
    paths: List[str] = []
    for d in _FRONTEND_SOURCE_DIRS:
        for base, _dirs, files in os.walk(os.path.join(root, d)):
            for f in files:
                if f.endswith(".py"):
                    paths.append(os.path.join(base, f))
    paths.extend(os.path.join(root, f) for f in _FRONTEND_SOURCE_FILES)
    return sorted(paths)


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
    for p in frontend_sources(ROOT):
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

def _load_rgb(path: str) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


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
    raise SystemExit(main())
