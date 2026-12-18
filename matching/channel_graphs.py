"""Stage 3.1/3.2/3.3 -- STRICT CHANNEL PARTITION, channel subgraphs, the channel-local k-NN,
the cross-channel binding bridge, the per-channel aligner, the fused pair score, the reserved
channel nulls, the cohort contrast and the post-fusion multi-view wrapper.

ONE PARTITION, FOUR CHANNELS, ZERO OVERLAP.
Every lens class belongs to exactly one of BOUNDARY / COLOUR / SURFACE / STRUCTURE
(`CHANNEL_CLASSES`, `channel_of`).  There is NO fifth Content channel: the four classes that
are not part of the partition (EffectPresent, Keypoint, Motion, Size -- declared but never
emitted on the ETH-80 path) return ``None`` from `channel_of` and are absent from every
channel subgraph.  DENSE_FIELD is a SURFACE member; DENSE_FIELD_CHROMA is a COLOUR member;
the SURFACE ablations (`SURFACE_NO_DENSE`, `SURFACE_NO_TB`, `SURFACE_CORE`) are views of one
channel, never channels of their own.

A3 -- NO FAKE COORDINATES.  `orchestration/binder.py` deliberately blocks folded attribute
nodes from arbitrary anchors: only nodes that GENUINELY carry a position may take part in a
spatial relation.  This module never writes into a graph; `channel_subgraphs` builds NEW
`Subgraph` objects carrying only what the channel has:
  * the channel's nodes (filtered by signature class);
  * the channel's NATIVE edges (both endpoints in the channel) with their params/weights;
  * CHANNEL-LOCAL spatial k-NN edges (`k = MATCH_CHANNEL_KNN_K`, default 12, within
    `MATCH_CHANNEL_KNN_RADIUS_SCALES` = 4.0 of the source node's own scale unit) computed
    ONLY among genuinely anchored channel nodes (a node is anchored iff it has a usable
    (x, y) entry in `anchor_of_node`).  The selector is the tree's own
    `placement_edges.select_targets`: a per-SOURCE directed list, k nearest targets within
    the radius of the source's scale, ordered by (distance, canonical key).  A pair the
    native graph ALREADY connects in EITHER direction is NOT duplicated -- the native edge
    and its parameters win.  A node with no anchor receives NO k-NN edge and is left out of
    the k-NN population; it keeps its native intra-channel edges.

THE CHANNEL-LOCAL k-NN EDGE.  Carried as ``EdgeType.SOURCE_FRAME_PLACEMENT`` with the
vector in the SOURCE node's own frame (`placement_edges.placement_vector_from`), quantised
through the join's own `EDGE_DENSE_PLACEMENT` bins (`placement_join._dense_edge_params`).
Frame and scale are read from the tree's OWN measured providers (`channel_frames`), never
invented:
  * `placement_edges.node_frames_keypoint_then_field` (the keypoint estimator, and the
    field fallback the recipe selects) when the pixels are handed over;
  * the join's own dense frame (`subgraph.dense_own_frames[node][0]`) for dense nodes;
  * the measured orientation a signature itself carries: `GABOR_RESPONSE` slot 0 is the
    Gabor bank index (step pi/12) and the keypoint signatures (CornerPoint/Blob/
    BoundaryArc) carry the floored theta bin over pi (12 bins, bin centre (q+0.5)*pi/12);
  * scale is `placement_edges.scale_map(subgraph)` (the channel's own median nearest-
    neighbour spacing over its anchored positions).  A node with none of these frames
    cannot SOURCE an edge (a spatial relation in an unmeasured frame is not a
    measurement); it may still be a TARGET (the target's position is all a vector needs).

CROSS-CHANNEL BINDING (`CrossChannelBridge`).  Edges of the graph whose endpoints sit in
DIFFERENT channels (or whose class is outside the partition) are never scored inside a
channel: they are the BINDING structure.  Every such edge whose type is in `BINDING_KINDS`
is recorded; the bridge measures, for one mapping A->B, how much of the cross-channel
structure is preserved: kappa in [0,1] = mass-weighted mean over kinds of
credit / (checkable_A + checkable_B), where an edge is checkable iff both of its endpoints
are mapped and the image pair carries an edge of the SAME kind; a checkable edge earns the
tree's typed edge credit (`joint_mcs.edge_pair_credit`, None = incomparable -> no credit).
No cross-channel binding structure on either side -> kappa = 1.0 (nothing to bind).

THE CHANNEL ALIGNER (`align_channels`).  Each channel subgraph pair is aligned independently
by the tree's own `global_consistency_alignment`, on the chance-corrected node-similarity
grid (the frozen unrelated-aligner node nulls, per shared class) with the channel's native +
k-NN edges, the match's own flags (`MATCH_SYSTEMATICITY_WEIGHT`, `MATCH_ALIGN_ROUNDS`,
the pair-eval budget, canonical edge order).  NO placement-side rescoring and NO dense boost
are applied inside a channel: the placement/dense content is the SURFACE/STRUCTURE node's
signature, and the dense content term is a separate channel-level question (Stage 4).  The
one node-similarity option is `MATCH_CHANNEL_COLOUR_LAB`: for COLOUR-channel anchored nodes
that carry raw CIELAB ring content in the image, the node similarity of those cells is the
matcher's own `placement_matcher._colour_sim` (pure chrominance, lam_L=0, label-free sigma),
replacing the class kernel; OFF (default), every cell is the registered kernel.

THE CHANNEL SCORE (`channel_score`).  The chance-corrected objective restricted to a
channel's own node/edge sets, mirroring `matching.objective.chance_corrected_objective`:
  node_query = sum_{mapped pairs with corrected > 0} corrected / |A_c|
  node_stored= same / |B_c|;  edge = min(1, credit / max(mass_a, mass_b))
score_c = measured_mean(measured terms) in [0,1].  Both the clipped score s_c (the channel's
public score) and the PRE-CLIP value x_c (sum of unclipped chance-corrected values of the
matched pairs, divided by the channel's node mass, averaged over the two sides measured) are
returned; x_c can be negative and is the quantity `channel_fusion.negative_evidence` reads
against `channel_fusion.raw_null` (which equals the channel null mu_c: the null IS the
calibration of the score itself; a negative raw tail is `x_c < mu_c` and `negative_evidence`
applies its declared 8% deadband).

THE CHANNEL NULL (`channel_null_profile.json`).  Per-channel nulls calibrated on the 16
RESERVED reference objects only (the same reserved set and the same 36-pair seeded plan the
M58 node-null calibrator uses; `work/tools/m64_channel_null.py`), with the same estimator
phrase as M58: the mean over the plan of the channel's OWN aligner score on UNRELATED
pairs, per channel.  A channel with no selected unrelated pairs is listed UNCALIBRATED
(sentinel null = 1.0 -> zero positive evidence, never a fabricated baseline).

THE FUSED PAIR SCORE (`fused_pair_score`).  `channel_fusion.pair_score(scores, nulls,
reliabilities, priors, preclip, raw_null, gamma, eta_bind, kappa_bind)` with reliabilities
1.0 for every present channel (both sides non-empty) and 0.0 only for an absent channel;
priors from `MATCH_CHANNEL_WEIGHTS`; binding (1-eta)+eta*kappa when MATCH_CHANNEL_BINDING
is on (eta = MATCH_CHANNEL_BINDING_WEIGHT), else eta 0.0.

THE COHORT CONTRAST (`cohort_refuse`/`cohort_pair_scores`).  After the per-candidate pair
scores, ONE weight vector is computed over the query's whole candidate cohort
(`channel_fusion.cohort_score`) and every candidate is re-fused under it (MATCH_COHORT_CONTRAST).

THE MULTI-VIEW WRAPPER (`multiview_pair_score`).  For a gallery object with several stored
views, every view is scored through the SAME channel pipeline (own partition, own subgraphs,
own alignments, own pair_score) and the OBJECT's score is MAX over the views.  The cohort
contrast then runs ONCE at object level over {(G_i, v*(G_i))}.  max_v is NEVER taken inside
a channel before fusion (that would fuse a different view per channel).
"""
from __future__ import annotations

import math
import threading
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

CHANNELS: Tuple[str, ...] = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")

#: THE PARTITION (Stage 3.1, from the Phase 2B gate; disjoint, covering every emitted class).
CHANNEL_CLASSES: Dict[str, Tuple[str, ...]] = {
    "BOUNDARY": ("CONTOUR_PEAK", "PEAK_CHAIN", "Contour", "ContourFragment", "BorderOwnership",
                 "Boundary", "BoundaryArc", "Corner", "CornerPoint", "Junction", "T", "Y",
                 "L", "Arrow", "EndStopped", "IllusoryContour"),
    "COLOUR": ("Color", "ColorBoundary", "Onset", "DENSE_FIELD_CHROMA"),
    "SURFACE": ("Surface", "SurfaceFragment", "Texture", "TextureBoundary", "Orientation",
                "OrientationPol", "Polarity", "DENSE_FIELD"),
    "STRUCTURE": ("RegionShape", "CurveComplex", "Position", "Blob"),
}

SURFACE_ABLATED: Tuple[str, ...] = ("DENSE_FIELD", "TextureBoundary")
SURFACE_NO_DENSE: Tuple[str, ...] = tuple(c for c in CHANNEL_CLASSES["SURFACE"]
                                          if c != "DENSE_FIELD")
SURFACE_NO_TB: Tuple[str, ...] = tuple(c for c in CHANNEL_CLASSES["SURFACE"]
                                       if c != "TextureBoundary")
SURFACE_CORE: Tuple[str, ...] = tuple(c for c in CHANNEL_CLASSES["SURFACE"]
                                      if c not in SURFACE_ABLATED)

UNPARTITIONED_CLASSES: Tuple[str, ...] = ("EffectPresent", "Keypoint", "Motion", "Size")

#: THE CROSS-CHANNEL BINDING KINDS (names compared on `EdgeType.name` / str(et)).
BINDING_KINDS: Tuple[str, ...] = ("BORDER_OWNERSHIP_EDGE", "TEXTURE_BOUNDARY_EDGE",
                                  "SOURCE_FRAME_PLACEMENT", "CURVE_CONTAINMENT",
                                  "PART_CONTAINMENT", "SURFACE_GROUPING")

_CLASS_TO_CHANNEL: Dict[str, str] = {c: ch for ch, cs in CHANNEL_CLASSES.items() for c in cs}


# ---------------------------------------------------------------------------------------------
# the partition
# ---------------------------------------------------------------------------------------------
def channel_of(class_name: Any) -> Optional[str]:
    """The channel a lens class belongs to, or None when it is not in the partition."""
    if class_name is None:
        return None
    return _CLASS_TO_CHANNEL.get(str(class_name))


def assert_partition() -> None:
    """Raises AssertionError if the partition overlaps or a class is in two channels."""
    seen: Dict[str, str] = {}
    for ch in CHANNELS:
        for c in CHANNEL_CLASSES[ch]:
            if c in seen:
                raise AssertionError("class %r in two channels: %s, %s" % (c, seen[c], ch))
            seen[c] = ch


def partition_digest() -> Dict[str, Any]:
    """A canonical, JSON-able description of the partition (for null-profile provenance)."""
    return {
        "channels": list(CHANNELS),
        "channel_classes": {ch: list(CHANNEL_CLASSES[ch]) for ch in CHANNELS},
        "unpartitioned": list(UNPARTITIONED_CLASSES),
        "surface_ablations": {
            "SURFACE_NO_DENSE": list(SURFACE_NO_DENSE),
            "SURFACE_NO_TB": list(SURFACE_NO_TB),
            "SURFACE_CORE": list(SURFACE_CORE),
        },
        "binding_kinds": list(BINDING_KINDS),
    }


# ---------------------------------------------------------------------------------------------
# flags (read at call time; all default OFF)
# ---------------------------------------------------------------------------------------------
def _flag(name: str, default: Any) -> Any:
    import parameters as P
    return getattr(P, name, default)


def segregated_channels_enabled() -> bool:
    return bool(_flag("MATCH_SEGREGATED_CHANNELS", False))


def knn_k() -> int:
    return int(_flag("MATCH_CHANNEL_KNN_K", 12))


def knn_radius_scales() -> float:
    return float(_flag("MATCH_CHANNEL_KNN_RADIUS_SCALES", 4.0))


def dense_field_in_surface() -> bool:
    """The DENSE_FIELD ablation switch: False = DENSE_FIELD leaves the partition."""
    return bool(_flag("MATCH_CHANNEL_DENSE_FIELD", True))


def colour_lab_enabled() -> bool:
    return bool(_flag("MATCH_CHANNEL_COLOUR_LAB", False))


def binding_enabled() -> bool:
    return bool(_flag("MATCH_CHANNEL_BINDING", False))


def binding_weight() -> float:
    return float(_flag("MATCH_CHANNEL_BINDING_WEIGHT", 0.0))


def cohort_contrast_enabled() -> bool:
    return bool(_flag("MATCH_COHORT_CONTRAST", False))


def channel_reliability_enabled() -> bool:
    """[M65 / STAGE 5] Label-free per-pair channel reliability (default OFF)."""
    return bool(_flag("MATCH_S5_CHANNEL_RELIABILITY", False))


def channel_reliability_params() -> Dict[str, float]:
    """The Stage 5 reliability constants (alpha on positive evidence, floor)."""
    return {"alpha": float(_flag("MATCH_S5_CHANNEL_RELIABILITY_ALPHA", 0.5)),
            "floor": float(_flag("MATCH_S5_CHANNEL_RELIABILITY_FLOOR", 0.05))}


def cohort_gate_params() -> Dict[str, float]:
    """The cohort gate thresholds (Stage 4 defaults 0.25 / 0.20 when unset)."""
    return {"signal_gate": float(_flag("MATCH_COHORT_SIGNAL_GATE", 0.25)),
            "shrink_floor": float(_flag("MATCH_COHORT_SHRINK_FLOOR", 0.20))}


def multiview_enabled() -> bool:
    return bool(_flag("MATCH_MULTIVIEW", False))


def fusion_kwargs() -> Dict[str, float]:
    """The declared fusion constants, read at call time (channel_fusion is CALLED with them)."""
    return {
        "beta": float(_flag("MATCH_CHANNEL_FUSION_BETA", 0.55)),
        "lam": float(_flag("MATCH_CHANNEL_FUSION_LAMBDA", 0.60)),
        "p": float(_flag("MATCH_CHANNEL_FUSION_P", 3.0)),
        "gamma": float(_flag("MATCH_CHANNEL_GAMMA", 0.0)),
        "delta": float(_flag("MATCH_CHANNEL_NEG_DELTA", 0.08)),
    }


def channel_priors() -> Dict[str, float]:
    """The per-channel prior weights, read from MATCH_CHANNEL_WEIGHTS ("w1,w2,w3,w4").

    Four comma-separated finite non-negative floats in CHANNELS order; an unparseable or
    wrong-length value falls back to all ones (equal priors) rather than inventing a weight.
    """
    raw = str(_flag("MATCH_CHANNEL_WEIGHTS", "1,1,1,1"))
    parts = [p.strip() for p in raw.split(",") if p.strip() != ""]
    out: Dict[str, float] = {}
    if len(parts) == len(CHANNELS):
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            vals = []
        if len(vals) == len(CHANNELS) and all(math.isfinite(v) and v >= 0.0 for v in vals):
            for ch, v in zip(CHANNELS, vals):
                out[ch] = float(v)
    if not out:
        out = {ch: 1.0 for ch in CHANNELS}
    return out


def _channel_classes_for(channel: str, *, dense_field: Optional[bool] = None) -> Tuple[str, ...]:
    """The classes of one channel under the current DENSE_FIELD ablation setting."""
    classes = CHANNEL_CLASSES.get(channel, ())
    if channel != "SURFACE":
        return tuple(classes)
    keep = dense_field_in_surface() if dense_field is None else bool(dense_field)
    if keep:
        return tuple(classes)
    return tuple(c for c in classes if c != "DENSE_FIELD")


# ---------------------------------------------------------------------------------------------
# signatures and anchors
# ---------------------------------------------------------------------------------------------
def _class_of_sigs(sigs: Any, node: int) -> str:
    entry = None
    if sigs is not None:
        entry = sigs.get(node)
        if entry is None:
            entry = sigs.get(int(node))
    if entry is None:
        return ""
    if isinstance(entry, (tuple, list)) and len(entry) >= 1:
        return str(entry[0])
    return str(getattr(entry, "class_", "") or "")


def _class_of_node(subgraph: Any, sigs: Any, node: int) -> str:
    """The class of one node: the explicit `sigs` map first, the subgraph's own `sigs` next."""
    c = _class_of_sigs(sigs, node)
    if c:
        return c
    own = getattr(subgraph, "sigs", None)
    if own:
        return _class_of_sigs(own, node)
    return ""


def _effective_sigs(subgraph: Any, sigs: Optional[Any] = None) -> Any:
    if sigs is not None:
        return sigs
    return getattr(subgraph, "sigs", None) or {}


def _anchor_xy(anchor: Any) -> Optional[Tuple[float, float]]:
    """A usable (x, y) from a node's anchor entry, or None (never invent coordinates, A3)."""
    if anchor is None:
        return None
    try:
        x = float(anchor[0])
        y = float(anchor[1])
    except (TypeError, ValueError, IndexError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (x, y)


def anchored_nodes(subgraph: Any, nodes: Optional[Iterable[int]] = None
                   ) -> Dict[int, Tuple[float, float]]:
    """node -> (x, y) for every node of `subgraph` (or the given subset) that has one."""
    anchors = getattr(subgraph, "anchor_of_node", None) or {}
    want = (None if nodes is None else set(int(n) for n in nodes))
    out: Dict[int, Tuple[float, float]] = {}
    for n in (sorted(subgraph.nodes) if want is None else sorted(want)):
        ni = int(n)
        if want is not None and ni not in want:
            continue
        xy = _anchor_xy(anchors.get(ni))
        if xy is not None:
            out[ni] = xy
    return out


# ---------------------------------------------------------------------------------------------
# native edges, channel slicing
# ---------------------------------------------------------------------------------------------
def _edge_name(et: Any) -> str:
    return str(getattr(et, "name", et))


#: [M45-style] the aligner asks the same (x, y, u, v, et) edge question far more often than
#: there are edges -- the monolith memoises its `edge_sim`, so every per-channel aligner must
#: too (BOUNDARY measured 240 s unmemoised vs 27 s memoised on one pair).
#:
#: [M66 / B7] The cache is a bounded LRU (eviction removes the LEAST RECENTLY USED graph
#: context instead of `.clear()`-ing all 32 entries, which thrashed on alternating pairs),
#: guarded by a lock for mutation, and motif enumeration is bounded: a node whose combined
#: neighbourhood exceeds `_S6_MOTIF_MAX_NEIGHBORS` gets no motif keys (absence is neutral),
#: so the O(deg^2) size-4 walk cannot blow up on a dense k-NN node.  Motif keys are built
#: from broad signature CLASSES (not per-view quantized pattern hashes), so the same
#: physical motif survives a rotated stored view.
_S6_EDGE_CONTEXTS: "OrderedDict[int, Any]" = OrderedDict()
_S6_EDGE_CONTEXT_LOCK = threading.Lock()
_S6_EDGE_CONTEXT_MAX = 16
_S6_MOTIF_MAX_NEIGHBORS = 24


def _s6_edge_weight(profile: Any, channel: str, graph: Any, x: int, y: int, et: Any,
                    sigs: Any) -> float:
    import itertools
    import matching.joint_mcs as J
    ep = J._lookup_edge_params(getattr(graph, "edge_params", None), int(x), int(y), et)
    gid = id(graph)
    ctx = _S6_EDGE_CONTEXTS.get(gid)
    if ctx is None or ctx["graph"] is not graph:
        adjacency: Dict[int, set] = {}
        for a, b, _type in getattr(graph, "edges", ()) or ():
            adjacency.setdefault(int(a), set()).add(int(b))
            adjacency.setdefault(int(b), set()).add(int(a))
        patterns: Dict[int, str] = {}
        for n, e in sigs.items():
            if not e:
                continue
            cls = (e[0] if isinstance(e, (tuple, list)) and len(e) >= 1
                   else getattr(e, "class_", ""))
            if cls:
                patterns[int(n)] = str(cls)
        ctx = {"graph": graph, "adjacency": adjacency, "patterns": patterns, "motifs": {}}
        with _S6_EDGE_CONTEXT_LOCK:
            if len(_S6_EDGE_CONTEXTS) >= _S6_EDGE_CONTEXT_MAX:
                _S6_EDGE_CONTEXTS.popitem(last=False)      # LRU eviction, never a full clear
            _S6_EDGE_CONTEXTS[gid] = ctx
    edge_key = (min(int(x), int(y)), max(int(x), int(y)))
    motif_keys = ctx["motifs"].get(edge_key)
    if motif_keys is None:
        endpoints = {int(x), int(y)}
        neighbors = sorted((ctx["adjacency"].get(int(x), set()) |
                            ctx["adjacency"].get(int(y), set())) - endpoints)
        if len(neighbors) > _S6_MOTIF_MAX_NEIGHBORS:
            motif_keys = ()                                # [B7] bounded degree: no walk
        else:
            patterns = ctx["patterns"]
            motif_keys = []
            for size in (2, 3, 4):
                for extra in itertools.combinations(neighbors, size - 2):
                    ids = sorted(endpoints | set(extra))
                    if all(n in patterns for n in ids):
                        motif_keys.append("motif%d:" % size +
                                          "|".join(sorted(patterns[n] for n in ids)))
            motif_keys = tuple(motif_keys)
        ctx["motifs"][edge_key] = motif_keys
    return profile.edge_weight(channel, et, ep, motif_keys)


def memoized_edge_pair_credit(sub_a: Any, sub_b: Any, learned_weight_fn=None) -> Any:
    from functools import lru_cache
    import matching.joint_mcs as J

    def _edge_weight(graph: Any, x: int, y: int, et: Any) -> float:
        ep = J._lookup_edge_params(getattr(graph, "edge_params", None), x, y, et)
        confidence = float(getattr(ep, "confidence", 1.0)) if ep is not None else 1.0
        learned = (float(learned_weight_fn(graph, x, y, et, ep))
                   if learned_weight_fn is not None else 1.0)
        return confidence * learned

    def _align_edge_weight(x: int, y: int, et: Any) -> float:
        return _edge_weight(sub_a, x, y, et)

    @lru_cache(maxsize=None)
    def edge_sim(x: int, y: int, u: int, v: int, et: Any) -> Any:
        return J.edge_pair_credit(sub_a, sub_b, x, y, u, v, et,
                                  edge_weight_fn=_align_edge_weight)

    edge_sim._align_edge_weight = _align_edge_weight            # type: ignore[attr-defined]
    return edge_sim


def _native_channel_edges(subgraph: Any, classes: Mapping[int, str]
                          ) -> Tuple[frozenset, Dict[Any, Any], Dict[Any, float]]:
    """The channel's native edges (BOTH endpoints in the same channel) and their payloads."""
    edges = set()
    params: Dict[Any, Any] = {}
    weights: Dict[Any, float] = {}
    ep = getattr(subgraph, "edge_params", None) or {}
    ew = getattr(subgraph, "weights", None) or {}
    for x, y, et in subgraph.edges:
        xi, yi = int(x), int(y)
        cx = classes.get(xi)
        cy = classes.get(yi)
        if cx is None or cy is None or cx != cy:
            continue
        edges.add((xi, yi, et))
        key = (xi, yi, et)
        if key in ep:
            params[key] = ep[key]
        if ew and key in ew:
            weights[key] = ew[key]
    return frozenset(edges), params, weights


# ---------------------------------------------------------------------------------------------
# channel-local spatial k-NN (genuinely anchored nodes only, A3)
# ---------------------------------------------------------------------------------------------
def _median_nn_spacing(points: Sequence[Tuple[float, float]]) -> Optional[float]:
    from matching.placement import median_nn_spacing
    return median_nn_spacing(points)


def channel_frames(subgraph: Any, image: Any = None) -> Dict[int, float]:
    """node -> axial frame theta, from the tree's OWN measured sources only (A3).

    In order:
      1. the shipped provider `placement_edges.node_frames_keypoint_then_field(subgraph,
         image)` (keypoint estimator first, the single 7x7 field where it has no frame),
         when the pixels are handed over;
      2. the join's own dense frames (`subgraph.dense_own_frames[node][0]`), the dense
         field's measured theta for every dense node;
      3. the measured orientation a signature itself carries: `GABOR_RESPONSE` slot 0 is the
         Gabor bank index (step pi/12) and the keypoint signatures (CornerPoint/Blob/
         BoundaryArc) carry the floored theta bin over pi (12 bins) at slot 0.
    No frame is invented: a node with none of these is absent and cannot SOURCE a k-NN edge.
    """
    frames: Dict[int, float] = {}
    if image is not None:
        from matching import placement_edges as PE
        try:
            th, _src = PE.node_frames_keypoint_then_field(subgraph, image)
            for k, v in (th or {}).items():
                if v is not None and math.isfinite(float(v)):
                    frames[int(k)] = float(v)
        except Exception:
            pass
    own = getattr(subgraph, "dense_own_frames", None) or {}
    for n, ent in own.items():
        try:
            th = float(ent[0])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(th) and int(n) not in frames:
            frames[int(n)] = th
    sigs = getattr(subgraph, "sigs", None) or {}
    for n in sorted(int(x) for x in subgraph.nodes):
        if n in frames:
            continue
        entry = sigs.get(n)
        if entry is None:
            continue
        sig = entry[1] if isinstance(entry, (tuple, list)) and len(entry) >= 2 else entry
        q = getattr(sig, "quantized", None) or ()
        rel = str(getattr(sig, "relation", "") or "")
        cls = str(getattr(sig, "class_", "") or (entry[0] if isinstance(entry, (tuple, list)) else ""))
        th = None
        try:
            if rel == "GABOR_RESPONSE" and len(q) >= 1:
                th = float(q[0]) * (math.pi / 12.0)            # bank index, step pi/12
            elif cls in ("CornerPoint", "Blob", "BoundaryArc") and len(q) >= 1:
                th = (float(q[0]) + 0.5) * (math.pi / 12.0)     # floored bin centre over pi
        except (TypeError, ValueError):
            th = None
        if th is not None and math.isfinite(th):
            frames[n] = float(th)
    return frames


def channel_knn_edges(subgraph: Any, sigs: Any, nodes: Sequence[int], *,
                      image: Any = None, k: Optional[int] = None,
                      radius_scales: Optional[float] = None,
                      ) -> Dict[Tuple[int, int, Any], Tuple[Any, Any]]:
    """Channel-local spatial k-NN edges over the channel's genuinely anchored nodes.

    Mirrors `placement_edges.build_edges` exactly, restricted to one channel:
      * positions  = the channel nodes that carry a real (x, y) anchor (`anchor_of_node`);
      * frames     = `channel_frames` (the tree's measured providers, union with the join's
                     own dense frames and the signatures' measured orientation);
      * scales     = `placement_edges.scale_map(subgraph)` (the channel's own median nearest-
                     neighbour spacing sigma over its anchored positions -- the field's own
                     length unit);
      * targets    = `placement_edges.select_targets(subgraph, frames, positions, scales,
                     k=MATCH_CHANNEL_KNN_K, radius_scales=MATCH_CHANNEL_KNN_RADIUS_SCALES)`:
                     k nearest targets within radius_scales * scale of the SOURCE's own
                     scale, ordered by (distance, canonical key), ties by canonical key;
      * vector     = `placement_edges.placement_vector_from(_Proxy(anchors, dense_own_frames),
                     u, v, frames[u], scales[u])` -- the u-frame vector, with the target's
                     own scale (dense support) entering the log_scale slot;
      * payload    = `placement_join._dense_edge_params(vec)` (the join's EDGE_DENSE_PLACEMENT
                     bins), as every SOURCE_FRAME_PLACEMENT edge the join writes.

    A source must be in ``frames`` AND ``positions`` AND ``scales`` (the `select_targets`
    contract).  A key already carried natively by the subgraph is skipped (the native edge
    and its parameters win; nothing is overwritten).
    """
    from core.types import EdgeType
    from matching import placement_edges as PE
    from matching import placement_join as PJ

    kk = int(k if k is not None else knn_k())
    rad = float(radius_scales if radius_scales is not None else knn_radius_scales())
    if kk <= 0 or rad <= 0.0:
        return {}
    node_set = set(int(n) for n in nodes)
    anchors = getattr(subgraph, "anchor_of_node", None) or {}
    pos: Dict[int, Tuple[float, float]] = {}
    for n in sorted(node_set):
        xy = _anchor_xy(anchors.get(n))
        if xy is not None:
            pos[n] = xy
    if len(pos) < 2:
        return {}
    scales = PE.scale_map(subgraph, fallback=None)
    scales = {int(n): float(v) for n, v in scales.items() if int(n) in node_set and v}
    if not scales or not (min(scales.values()) > 0.0):
        return {}
    frames = channel_frames(subgraph, image=image)
    frames = {int(n): float(t) for n, t in frames.items() if int(n) in pos}
    if not frames:
        return {}
    targets = PE.select_targets(subgraph, frames, pos, scales, k=kk, radius_scales=rad)
    if not targets:
        return {}
    own = getattr(subgraph, "dense_own_frames", None) or {}
    proxy = PJ._Proxy(pos, own)
    #: a pair the native graph ALREADY connects in EITHER direction keeps the native edge
    #: (and its parameters): the channel k-NN never overwrites or duplicates one.
    native: set = set()
    for x, y, et in subgraph.edges:
        if getattr(et, "name", "") == "SOURCE_FRAME_PLACEMENT":
            native.add((int(x), int(y)))
            native.add((int(y), int(x)))
    out: Dict[Tuple[int, int, Any], Tuple[Any, Any]] = {}
    for u in sorted(targets):
        th = frames.get(int(u))
        sc = scales.get(int(u), 0.0)
        if th is None or not sc or sc <= 0.0:
            continue
        for v in targets[u]:
            v = int(v)
            if (int(u), v) in native:
                continue
            vec = PE.placement_vector_from(proxy, int(u), v, float(th), float(sc))
            if vec is None:
                continue
            out[(int(u), v, EdgeType.SOURCE_FRAME_PLACEMENT)] = (
                vec, PJ._dense_edge_params(vec))
    return out


# ---------------------------------------------------------------------------------------------
# building channel subgraphs
# ---------------------------------------------------------------------------------------------
def _empty_channel_subgraph() -> Any:
    from core.graph_types import Subgraph
    return Subgraph(nodes=frozenset(), edges=frozenset(), edge_params={}, weights={})


def _channel_subgraph(subgraph: Any, all_sigs: Any, channel: str, nodes: Sequence[int],
                      classes: Sequence[str], *, knn: bool = True, image: Any = None) -> Any:
    """A REAL topological subgraph for one channel: native intra-channel edges + k-NN."""
    from core.graph_types import Subgraph

    node_set = frozenset(int(n) for n in nodes)
    if not node_set:
        return _empty_channel_subgraph()
    allowed = set(classes)
    class_of: Dict[int, str] = {}
    for n in node_set:
        c = _class_of_node(subgraph, all_sigs, n)
        if c in allowed:
            class_of[n] = channel
    nodes_keep = frozenset(n for n in node_set if n in class_of)
    if not nodes_keep:
        return _empty_channel_subgraph()
    native_edges, native_params, native_weights = _native_channel_edges(subgraph, class_of)
    # native edges were filtered over `class_of`; keep only pairs inside nodes_keep
    edges = set(e for e in native_edges
                if int(e[0]) in nodes_keep and int(e[1]) in nodes_keep)
    params: Dict[Any, Any] = {k: v for k, v in native_params.items()
                              if int(k[0]) in nodes_keep and int(k[1]) in nodes_keep}
    weights: Dict[Any, float] = {k: v for k, v in native_weights.items()
                                 if int(k[0]) in nodes_keep and int(k[1]) in nodes_keep}
    sub = Subgraph(nodes=nodes_keep, edges=frozenset(edges), edge_params=params,
                   weights=weights)
    # the channel's own anchored nodes: only what the parent genuinely carries (A3)
    parent_anchors = getattr(subgraph, "anchor_of_node", None) or {}
    sub.anchor_of_node = {int(n): parent_anchors[int(n)] for n in nodes_keep
                          if int(n) in parent_anchors}
    # the channel's own signatures (keypoint sigma rule reads subgraph.sigs; the provider
    # iterates subgraph.nodes, so a filtered map is exact and cannot leak another channel)
    sub.sigs = {int(n): all_sigs[int(n)] for n in nodes_keep
                if all_sigs is not None and int(n) in all_sigs}
    # the join's dense frames for the channel's dense nodes (target log_scale + frame)
    own = getattr(subgraph, "dense_own_frames", None) or {}
    if own:
        object.__setattr__(sub, "dense_own_frames",
                           {int(n): own[int(n)] for n in nodes_keep if int(n) in own})
    knn_count = 0
    if knn:
        knn_edges = channel_knn_edges(sub, all_sigs, sorted(nodes_keep), image=image)
        for key, (vec, ep) in knn_edges.items():
            if key[0] not in nodes_keep or key[1] not in nodes_keep:
                continue
            if key in sub.edges:
                continue
            edges.add(key)
            params[key] = ep
            weights[key] = 1.0
            knn_count += 1
        sub.edges = frozenset(edges)
        sub.edge_params = params
        sub.weights = weights
    object.__setattr__(sub, "channel", channel)
    object.__setattr__(sub, "channel_knn_edges", int(knn_count))
    object.__setattr__(sub, "channel_classes", tuple(classes))
    return sub


def channel_subgraphs(subgraph: Any, sigs: Optional[Any] = None, *,
                      channels: Optional[Sequence[str]] = None,
                      knn: bool = True,
                      dense_field: Optional[bool] = None,
                      image: Any = None
                      ) -> Dict[str, Any]:
    """The four channel subgraphs of one graph, from the strict partition.

    ``sigs`` is the signature map (node -> (class, payload)); when None the subgraph's own
    ``sigs`` attribute (the joined graph carries one) is read.  A node whose class is not in
    the partition (the four unpartitioned classes, or no signature) is in NO channel.  The
    DENSE_FIELD ablation (``dense_field`` False, or MATCH_CHANNEL_DENSE_FIELD False) removes
    DENSE_FIELD from SURFACE.
    """
    all_sigs = _effective_sigs(subgraph, sigs)
    chan_list = tuple(channels) if channels is not None else CHANNELS
    by_class: Dict[str, List[int]] = {ch: [] for ch in chan_list}
    for n in sorted(int(x) for x in subgraph.nodes):
        c = _class_of_node(subgraph, all_sigs, n)
        if c == "DENSE_FIELD" and dense_field is not None and not dense_field:
            continue
        ch = channel_of(c)
        if ch is None or ch not in by_class:
            continue
        by_class[ch].append(n)
    out: Dict[str, Any] = {}
    for ch in chan_list:
        classes = _channel_classes_for(ch, dense_field=dense_field)
        out[ch] = _channel_subgraph(subgraph, all_sigs, ch, by_class[ch], classes, knn=knn,
                                    image=image)
    return out


def channel_presence(sub_a: Mapping[str, Any], sub_b: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for ch in CHANNELS:
        sa, sb = sub_a.get(ch), sub_b.get(ch)
        na = len(getattr(sa, "nodes", ()) or ()) if sa is not None else 0
        nb = len(getattr(sb, "nodes", ()) or ()) if sb is not None else 0
        out[ch] = {"present": (na > 0 and nb > 0), "n_nodes_a": int(na), "n_nodes_b": int(nb)}
    return out


def channel_reliabilities(sub_a: Mapping[str, Any], sub_b: Mapping[str, Any]) -> Dict[str, float]:
    """r_c = 0.0 ONLY when the channel is truly absent/unmeasured on EITHER side."""
    out: Dict[str, float] = {}
    for ch in CHANNELS:
        sa, sb = sub_a.get(ch), sub_b.get(ch)
        na = len(getattr(sa, "nodes", ()) or ()) if sa is not None else 0
        nb = len(getattr(sb, "nodes", ()) or ()) if sb is not None else 0
        out[ch] = 1.0 if (na > 0 and nb > 0) else 0.0
    return out


def channel_coverage(sub_a: Mapping[str, Any], sub_b: Mapping[str, Any],
                     mapping: Mapping[int, int]) -> Dict[str, float]:
    """sqrt(cov_A * cov_B) per channel: the symmetric geometric-mean node coverage."""
    out: Dict[str, float] = {}
    for ch in CHANNELS:
        sa, sb = sub_a.get(ch), sub_b.get(ch)
        sa_nodes = set(int(x) for x in (getattr(sa, "nodes", ()) or ())) if sa is not None else set()
        sb_nodes = set(int(x) for x in (getattr(sb, "nodes", ()) or ())) if sb is not None else set()
        na, nb = len(sa_nodes), len(sb_nodes)
        if na <= 0 or nb <= 0:
            out[ch] = 0.0
            continue
        m = sum(1 for u, v in mapping.items()
                if int(u) in sa_nodes and int(v) in sb_nodes)
        cov_a = min(1.0, m / float(na))
        cov_b = min(1.0, m / float(nb))
        out[ch] = math.sqrt(max(0.0, cov_a) * max(0.0, cov_b))
    return out


# ---------------------------------------------------------------------------------------------
# CrossChannelBridge
# ---------------------------------------------------------------------------------------------
class CrossChannelBridge:
    """The cross-channel BINDING structure of one graph (and its pair-level kappa)."""

    __slots__ = ("channel_of_node", "by_kind", "cross_edges", "n_nodes", "n_cross")

    def __init__(self, subgraph: Any, sigs: Optional[Any] = None) -> None:
        all_sigs = _effective_sigs(subgraph, sigs)
        self.channel_of_node: Dict[int, Optional[str]] = {}
        for n in sorted(int(x) for x in subgraph.nodes):
            c = _class_of_node(subgraph, all_sigs, n)
            self.channel_of_node[n] = channel_of(c)
        self.cross_edges: List[Tuple[int, int, Any]] = []
        by_kind: Dict[str, List[Tuple[int, int, Any]]] = {}
        name_set = set(BINDING_KINDS)
        for x, y, et in subgraph.edges:
            xi, yi = int(x), int(y)
            cx = self.channel_of_node.get(xi)
            cy = self.channel_of_node.get(yi)
            #: [M64 / STAGE 4.1 fix 1.1] BOTH endpoints must belong to a PARTITIONED
            #: channel: an edge touching an unpartitioned node (EffectPresent, Keypoint,
            #: Motion, Size) is never aligned by any channel, so it is not a channel
            #: binding either -- it must not inflate `mass_k` or drag kappa toward 0.
            #: Only a genuine CROSS-channel edge (cx != cy, both present) is binding.
            if cx is None or cy is None or cx == cy:
                continue
            nm = _edge_name(et)
            if nm not in name_set:
                continue
            e = (xi, yi, et)
            self.cross_edges.append(e)
            by_kind.setdefault(nm, []).append(e)
        self.by_kind = {k: sorted(v, key=lambda e: (e[0], e[1], _edge_name(e[2])))
                        for k, v in sorted(by_kind.items())}
        self.n_nodes = len(self.channel_of_node)
        self.n_cross = len(self.cross_edges)

    def kinds_present(self) -> Dict[str, int]:
        return {k: len(v) for k, v in self.by_kind.items()}

    def by_channel_pair(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for x, y, et in self.cross_edges:
            cx = self.channel_of_node.get(x) or "NONE"
            cy = self.channel_of_node.get(y) or "NONE"
            key = "%s->%s:%s" % (cx, cy, _edge_name(et))
            out[key] = out.get(key, 0) + 1
        return dict(sorted(out.items()))


def bridge_for(subgraph: Any, sigs: Optional[Any] = None) -> CrossChannelBridge:
    return CrossChannelBridge(subgraph, sigs)


def bridge_kappa(mapping: Mapping[int, int],
                 bridge_a: CrossChannelBridge, graph_a: Any,
                 bridge_b: CrossChannelBridge, graph_b: Any) -> Dict[str, Any]:
    """kappa in [0,1] -- how much of the cross-channel binding structure a mapping preserves.

    For each BINDING_KIND k present on either side: an A cross edge (x, y, et) of kind k is
    CHECKABLE iff both x and y are mapped; a checkable edge earns the tree's typed edge
    credit (`joint_mcs.edge_pair_credit`, None = incomparable -> no credit) when its image
    pair (u, v) carries an edge of the SAME kind on B; else 0.  Symmetric read from B's side
    through the inverse mapping.  kind kappa = credit_k / checkable_k; overall kappa is the
    mass-weighted mean over kinds (mass_k = n_a_k + n_b_k).  An empty cross structure on both
    sides -> kappa 1.0 (nothing to bind, nothing lost).
    """
    from matching.joint_mcs import edge_pair_credit
    from core.types import UNDIRECTED_EDGE_TYPES

    mp = {int(u): int(v) for u, v in mapping.items()}
    rev = {v: u for u, v in mp.items()}

    def _kind_index(br: CrossChannelBridge) -> Tuple[Dict[str, set], Dict[str, set]]:
        """(directed set, undirected set) per kind, with the tree's own orientation rule:
        an undirected relation is present in either endpoint order, a directed one only in its
        stored order (the exact rule `matching.objective` applies to edge presence)."""
        dir_s: Dict[str, set] = {}
        und_s: Dict[str, set] = {}
        for k, es in br.by_kind.items():
            d: set = set()
            u: set = set()
            for x, y, et in es:
                xi, yi = int(x), int(y)
                if et in UNDIRECTED_EDGE_TYPES:
                    u.add((min(xi, yi), max(xi, yi), et))
                else:
                    d.add((xi, yi, et))
            dir_s[k] = d
            und_s[k] = u
        return dir_s, und_s

    def _present(et: Any, u: int, v: int, dir_s: set, und_s: set) -> bool:
        if et in UNDIRECTED_EDGE_TYPES:
            return (min(u, v), max(u, v), et) in und_s
        return (u, v, et) in dir_s

    b_dir, b_und = _kind_index(bridge_b)
    a_dir, a_und = _kind_index(bridge_a)
    kinds = sorted(set(bridge_a.by_kind) | set(bridge_b.by_kind))
    total_mass = 0
    total_credit = 0.0
    by_kind: Dict[str, Any] = {}
    n_checkable = 0
    for k in kinds:
        ea = bridge_a.by_kind.get(k, ())
        eb = bridge_b.by_kind.get(k, ())
        mass_k = len(ea) + len(eb)
        ca = cb = 0.0
        na = nb = 0
        for x, y, et in ea:
            u = mp.get(int(x))
            v = mp.get(int(y))
            if u is None or v is None:
                continue
            na += 1
            if not _present(et, u, v, b_dir.get(k, set()), b_und.get(k, set())):
                continue
            got = edge_pair_credit(graph_a, graph_b, int(x), int(y), int(u), int(v), et)
            if got is None:
                continue
            ca += float(got)
        for x, y, et in eb:
            u = rev.get(int(x))
            v = rev.get(int(y))
            if u is None or v is None:
                continue
            nb += 1
            if not _present(et, u, v, a_dir.get(k, set()), a_und.get(k, set())):
                continue
            got = edge_pair_credit(graph_b, graph_a, int(x), int(y), int(u), int(v), et)
            if got is None:
                continue
            cb += float(got)
        denom = na + nb
        kappa_k = (ca + cb) / float(denom) if denom else 0.0
        by_kind[k] = {"kappa": float(kappa_k), "credit": float(ca + cb),
                      "checkable": int(denom), "mass": int(mass_k),
                      "n_a": len(ea), "n_b": len(eb)}
        total_mass += mass_k
        total_credit += ca + cb
        n_checkable += denom
    if total_mass <= 0:
        return {"kappa": 1.0, "by_kind": by_kind, "mass": 0, "credit": 0.0,
                "n_checkable": 0}
    num = 0.0
    for k in kinds:
        num += by_kind[k]["mass"] * by_kind[k]["kappa"]
    kappa = num / float(total_mass)
    return {"kappa": float(max(0.0, min(1.0, kappa))), "by_kind": by_kind,
            "mass": int(total_mass), "credit": float(total_credit),
            "n_checkable": int(n_checkable)}


# ---------------------------------------------------------------------------------------------
# the per-channel aligner (Stage 3.2)
# ---------------------------------------------------------------------------------------------
def _node_grid(sub_a: Any, sub_b: Any, na: Sequence[int], nb: Sequence[int],
               sigs_a: Any, sigs_b: Any, channel: str, images: Any = None,
               *, return_tau: bool = False
               ) -> Any:
    """The RAW (pre-null) |A| x |B| node-similarity grid for one channel.

    The registered class kernel with the kind gate (`_pair_sim_grid` semantics), optionally
    patched for COLOUR by the matcher's own `_colour_sim` when MATCH_CHANNEL_COLOUR_LAB is on.

    [M70 / Phase 0] ``return_tau=True`` also returns the per-cell tau matrix the
    feature-evidence transform used (None when that transform is off), so chance
    correction can push the null through the exact same map -- see
    ``objective.corrected_grid(..., tau_grid=...)``.  The grid itself is unchanged.
    """
    import numpy as np
    from memory.cores import _sig_similarity
    from matching.signature_matrix import signature_similarity_matrix

    ga = [(sigs_a.get(n) or (None, None))[1] for n in na]
    gb = [(sigs_b.get(n) or (None, None))[1] for n in nb]
    grid = np.asarray(signature_similarity_matrix(ga, gb, _sig_similarity), dtype=np.float64)
    ka = [(sigs_a.get(n) or (None,))[0] for n in na]
    kb = [(sigs_b.get(n) or (None,))[0] for n in nb]
    codes: Dict[Any, int] = {}
    ia = np.array([codes.setdefault(k, len(codes)) for k in ka], dtype=np.int64)
    ib = np.array([codes.setdefault(k, len(codes)) for k in kb], dtype=np.int64)
    grid *= (ia[:, None] == ib[None, :])
    if (channel == "COLOUR" and colour_lab_enabled() and images is not None
            and len(images) == 2 and images[0] is not None and images[1] is not None):
        grid = _colour_patch(grid, sub_a, sub_b, na, nb, sigs_a, sigs_b, images)
    tau_out = None
    if bool(_flag("MATCH_S6_FEATURE_EVIDENCE", False)):
        import core.types as T
        if getattr(T, "_SIMILARITY_IMPL", None) is not getattr(T, "_similarity_gaussian", None):
            #: [M66 / A1] FAIL LOUDLY: the tau remap inverts a Gaussian cell
            #: (`similarity(cell_deviance(cell), tau) == cell**(1/tau**2)`), which is
            #: meaningless on the linear-mode kernel.  Fit and score both read this guard.
            raise RuntimeError(
                "MATCH_S6_FEATURE_EVIDENCE requires SIMILARITY_MODE='gaussian': the "
                "tau remap inverts a Gaussian cell and is invalid under the linear "
                "similarity implementation")
        from matching.feature_evidence import (load_feature_evidence_profile, pattern_key,
                                               cell_deviance, similarity)
        prof = load_feature_evidence_profile()
        #: [M70 / Phase 0] hoisted OUT of the (i, j) loop: `pattern_key` is a sha1 over
        #: a JSON payload, so hashing per CELL was O(|A| x |B|) hashes of the same
        #: |B| descriptors.  Each side is hashed once per node now.
        pats_b = [pattern_key((sigs_b.get(v) or (None, None))[1]) for v in nb]
        tau_out = np.ones(grid.shape, dtype=np.float64)
        for i, u in enumerate(na):
            sa = (sigs_a.get(u) or (None, None))[1]
            ca = str(ka[i])
            pat_a = pattern_key(sa)
            for j in range(len(nb)):
                if ia[i] != ib[j] or grid[i, j] <= 0.0:
                    continue
                #: [M66 / A4] COMMUTATIVE: tau_for_pair(a, b) == tau_for_pair(b, a)
                #: (strict min of the learned pattern taus, then broad class), so
                #: grid(A, B) == grid(B, A) cell-for-cell and `align_channel_symmetric`
                #: cannot let the looser direction win.
                tau = prof.tau_for_pair(channel, pat_a, pats_b[j], ca, default=1.0)
                #: [M66 / A1] the deviance is the SCORING-SCALE quantity `select_tau`
                #: is fitted on (mixture cells included: fit reads the same cell and
                #: converts it with the same function).
                grid[i, j] = similarity(cell_deviance(grid[i, j]), tau)
                tau_out[i, j] = tau
    if return_tau:
        return grid, tau_out
    return grid


def _colour_patch(grid: Any, sub_a: Any, sub_b: Any, na: Sequence[int], nb: Sequence[int],
                  sigs_a: Any, sigs_b: Any, images: Any) -> Any:
    """Replace COLOUR-channel cells with the matcher's own raw-CIELAB `_colour_sim`.

    The ring content of an anchored node is the M28 place content: six CIELAB ring means at
    the node's own centroid and scale, read by `placement_content.features` and compared with
    `placement_content.similarity_lab` at the label-free sigma and lam_L (pure chrominance).
    A node without an anchor/scale has no colour and keeps its class-kernel cell.
    """
    import numpy as np
    from matching import placement_content as PC
    from matching import placement_matcher as PM
    sig = float(_flag("PLACEMENT_NODE_COLOUR_SIGMA", 0.31561305491994285))
    lam = float(_flag("PLACEMENT_NODE_COLOUR_LAM_L", 0.0))

    def _vecs(sub: Any, nodes: Sequence[int], img: Any) -> Dict[int, Any]:
        anchors = getattr(sub, "anchor_of_node", None) or {}
        out: Dict[int, Any] = {}
        ids: List[int] = []
        places: List[Dict[str, Any]] = []
        from matching.placement import median_nn_spacing
        pos = {int(n): (float(anchors[int(n)][0]), float(anchors[int(n)][1]))
               for n in nodes if int(n) in anchors}
        sp = median_nn_spacing(list(pos.values()))
        if sp is None or not (sp > 0.0):
            return out
        for u in nodes:
            p = pos.get(int(u))
            if p is None:
                continue
            ids.append(int(u))
            places.append({"x": p[0], "y": p[1], "s": float(sp), "theta": None})
        if not places:
            return out
        f = PC.features(img, places)
        for i, u in enumerate(ids):
            out[u] = np.asarray(f[i], dtype=np.float64)
        return out

    fa = _vecs(sub_a, na, images[0])
    fb = _vecs(sub_b, nb, images[1])
    if not fa or not fb:
        return grid
    out = np.array(grid, dtype=np.float64, copy=True)
    #: [M64 / STAGE 4.1 fix 1.4] CLASS-GATED PATCH, VECTORIZED.  The class kernel's grid
    #: is gated to same-class cells (cross-class similarity is 0.0); the colour patch
    #: must respect the SAME gate -- otherwise a COLOUR pair such as `Color` vs
    #: `DENSE_FIELD_CHROMA` gets a raw-CIELAB similarity the class kernel never assigned,
    #: and the chance-corrected grid (whose per-class null is undefined across classes)
    #: sees a value it was never calibrated for.  Group the anchored nodes by class and
    #: evaluate ONE `similarity_lab` matrix per shared class instead of a Python
    #: double loop over every cell.
    def _cls(sigs: Any, n: int) -> str:
        entry = sigs.get(n) if sigs is not None else None
        if entry is None:
            return ""
        if isinstance(entry, (tuple, list)) and len(entry) >= 1:
            return str(entry[0])
        return str(getattr(entry, "class_", "") or "")

    ia_by_cls: Dict[str, List[int]] = {}
    for i, u in enumerate(na):
        if int(u) in fa:
            ia_by_cls.setdefault(_cls(sigs_a, int(u)), []).append(i)
    ib_by_cls: Dict[str, List[int]] = {}
    for j, v in enumerate(nb):
        if int(v) in fb:
            ib_by_cls.setdefault(_cls(sigs_b, int(v)), []).append(j)
    for c in sorted(set(ia_by_cls) & set(ib_by_cls)):
        ia = ia_by_cls[c]
        ib = ib_by_cls[c]
        A = np.asarray([fa[int(na[i])] for i in ia], dtype=np.float64)
        B = np.asarray([fb[int(nb[j])] for j in ib], dtype=np.float64)
        S = np.asarray(PC.similarity_lab(A, B, sig, lam), dtype=np.float64)
        if S.ndim != 2:                                        # pragma: no cover - defensive
            S = np.atleast_2d(S)
        for r, i in enumerate(ia):
            for t, j in enumerate(ib):
                out[i, j] = float(S[r, t])
    return out


def align_channel(sub_a: Any, sub_b: Any, sigs_a: Any, sigs_b: Any, channel: str,
                  *, node_chance: Optional[Mapping[Any, float]] = None,
                  images: Any = None, budget_div: int = 1) -> Dict[str, Any]:
    """Align ONE channel pair independently and score it (clipped s_c and pre-clip x_c).

    The tree's own `global_consistency_alignment` runs on the chance-corrected grid with the
    channel's native + k-NN edges, the match's own systematicity weight, rounds and budget,
    and the monolith's edge-weight wiring (EdgeParams.confidence).  NO placement-side
    rescoring and NO dense boost are applied inside a channel: the channel is aligned on its
    own node-similarity grid, and its placement content enters through its k-NN edges (the
    channel subgraph's SOURCE_FRAME_PLACEMENT relations) and through the node signatures.
    Because the aligner's placement-side guard is keyed on the monolith flags
    (PLACEMENT_MATCHER_ENABLED / PLACEMENT_MATCHER_STRICT), those two are suspended for this
    call and restored in `finally`; nothing else reads them inside the aligner's node path.

    Returns the alignment's mapping, the channel score dict from `channel_score`, the number
    of nodes on each side, the per-channel node nulls used, and the alignment's own coverage.
    An empty channel on either side returns a present-empty record (mapping {}, score None).
    """
    import numpy as np
    import parameters as P
    from matching import objective as OBJ
    from matching.alignment import global_consistency_alignment
    from matching import joint_mcs as J

    na = sorted(int(n) for n in sub_a.nodes)
    nb = sorted(int(n) for n in sub_b.nodes)
    if not na or not nb:
        return {"channel": channel, "mapping": {}, "score": None, "preclip": None,
                "n_a": len(na), "n_b": len(nb), "empty": True, "present": False}
    grid, tau_grid = _node_grid(sub_a, sub_b, na, nb, sigs_a, sigs_b, channel,
                                images=images, return_tau=True)
    ka = [(sigs_a.get(n) or (None,))[0] for n in na]
    kb = [(sigs_b.get(n) or (None,))[0] for n in nb]
    if node_chance is None:
        try:
            node_chance = OBJ.node_null_levels(ka, kb)
        except KeyError:
            #: a shared class the frozen per-class profile does not account for is
            #: UNCALIBRATED: it gets the documented sentinel null 1.0 (zero chance-corrected
            #: credit), never a fabricated baseline.  The profile's own uncalibrated classes
            #: already come back with this value; only an undeclared class lands here.
            node_chance = {str(k): 1.0 for k in sorted(set(ka) & set(kb))}
    #: [M70 / Phase 0] `tau_grid` is None unless the FE transform ran; with it, the
    #: per-class null is tau-mapped per cell so at-chance earns exactly 0.0.
    cc = OBJ.corrected_grid(grid, ka, kb, node_chance, tau_grid=tau_grid)
    s6_features = bool(_flag("MATCH_S6_FEATURE_EVIDENCE", False))
    pair_weight_fn = None
    if s6_features:
        from matching.feature_evidence import load_feature_evidence_profile
        prof = load_feature_evidence_profile()
        wa = np.asarray([prof.node_weight(channel, (sigs_a.get(n) or (None, None))[1],
                                           broad_key=str(k)) for n, k in zip(na, ka)])
        wb = np.asarray([prof.node_weight(channel, (sigs_b.get(n) or (None, None))[1],
                                           broad_key=str(k)) for n, k in zip(nb, kb)])
        #: [M66 / B1] FIXED reference scale: the pair factor is min(wA, wB) with NO
        #: max(A, B) normalisation.  One 3.0 outlier weight in B can no longer shrink
        #: every normal 1.0 node of A to 1/3 (worst 1/60), and because the factor is a
        #: pure function of the pair's own weights it is comparable across candidates.
        pair_w = np.minimum(wa[:, None], wb[None, :])
        cc = cc * pair_w
        _ia = {n: i for i, n in enumerate(na)}
        _ib = {n: j for j, n in enumerate(nb)}

        def pair_weight_fn(u, v):
            """f(u, v) = min(wA, wB): the SAME factor the grid cell was scaled by."""
            return float(min(wa[_ia[int(u)]], wb[_ib[int(v)]]))

    edges_a = sorted(sub_a.edges, key=J.edge_key)
    edges_b = sorted(sub_b.edges, key=J.edge_key)

    def _edge_weight(graph, x, y, et):
        ep = J._lookup_edge_params(getattr(graph, "edge_params", None), x, y, et)
        return float(getattr(ep, "confidence", 1.0)) if ep is not None else 1.0

    def _align_edge_weight(x, y, et):
        return _edge_weight(sub_a, x, y, et)

    edge_weight_fn_b = None
    edge_sim = memoized_edge_pair_credit(sub_a, sub_b, None)
    _align_edge_weight = edge_sim._align_edge_weight
    if s6_features:
        from matching.feature_evidence import load_feature_evidence_profile
        from core.types import UNDIRECTED_EDGE_TYPES
        profile = load_feature_evidence_profile()
        #: [M66 / A2 + A3] PER-GRAPH DISPATCH.  The A fn reads graph A, the B fn reads
        #: graph B -- the old single fn was hard-bound to `sub_a` and was evaluated at
        #: B's node ids in the v-side walk (a value decided by accidental id collisions).
        #: Confidence no longer multiplies in: the reported `channel_score` edge credit
        #: is unweighted `edge_pair_credit` times min(wA, wB), so the solver objective
        #: now uses the SAME pair rule (A3).
        #:
        #: [M66 perf fix] PRECOMPUTED O(1) WEIGHT TABLES.  `_relational_agreement` calls
        #: `edge_weight_fn` / `edge_weight_fn_b` millions of times per pair (every
        #: relation of every candidate pair, both directions) -- calling `_s6_edge_weight`
        #: there rebuilt string motif keys and ran `exp(mean(log(...)))` per call and put
        #: the pair at 133-334 s of align time.  The full per-edge table is built ONCE
        #: here (O(E), touching the LRU context exactly twice per pair so packing/scoring
        #: cannot thrash it), and the hot loop becomes a tuple dict lookup.  Undirected
        #: edges are keyed in BOTH endpoint orientations because the incidence may hand
        #: back either one; a key that still misses (a directed edge stored in the
        #: opposite orientation, a relation the graph does not declare) falls back to the
        #: exact `_s6_edge_weight` computation, so semantics are unchanged.
        def _weight_table(graph: Any, graph_sigs: Any, edges: Any) -> Dict[Tuple, float]:
            table: Dict[Tuple, float] = {}
            for e in edges:
                x, y, et = int(e[0]), int(e[1]), e[2]
                w = _s6_edge_weight(profile, channel, graph, x, y, et, graph_sigs)
                table[(x, y, et)] = w
                if et in UNDIRECTED_EDGE_TYPES:
                    table[(y, x, et)] = w
            return table

        _wt_a = _weight_table(sub_a, sigs_a, edges_a)
        _wt_b = _weight_table(sub_b, sigs_b, edges_b)

        def edge_weight_fn(x, y, et):
            w = _wt_a.get((x, y, et))
            return (_s6_edge_weight(profile, channel, sub_a, x, y, et, sigs_a)
                    if w is None else w)

        def edge_weight_fn_b(x, y, et):
            w = _wt_b.get((x, y, et))
            return (_s6_edge_weight(profile, channel, sub_b, x, y, et, sigs_b)
                    if w is None else w)
    else:
        edge_weight_fn = _align_edge_weight

    #: the unmatched price (the monolith's own arithmetic; MATCH_UNMATCHED_COST_DERIVED off
    #: by default leaves the declared constant).
    unmatched_cost = float(P.MATCH_UNMATCHED_COST)
    if bool(_flag("MATCH_UNMATCHED_COST_DERIVED", False)):
        iso_w = (min(float(_flag("MATCH_ISOLATED_NODE_WEIGHT", 1.0)), 0.5)
                 if bool(_flag("MATCH_EXCLUDE_ISOLATED_FROM_CORRESPONDENCE", False))
                 else float(_flag("MATCH_ISOLATED_NODE_WEIGHT", 1.0)))
        if s6_features:
            #: [M66 / B2] the derived price is read from the WEIGHTED corrected cells --
            #: the exact scale of the matrix the aligner gates -- so a shrunken cell
            #: cannot fall below an unweighted floor.  S5 (S6 off) keeps the shipped
            #: raw-grid arithmetic bit-identically.
            pos = [float(cc[i, j]) for i in range(len(na)) for j in range(len(nb))
                   if float(cc[i, j]) > 0.0]
        else:
            pos = [float(v) for i, u in enumerate(na) for j, v in enumerate(nb)
                   if float(grid[i, j]) > 0.0]
        unmatched_cost = ((math.fsum(pos) / len(pos))
                          * (1.0 - float(P.MATCH_SYSTEMATICITY_WEIGHT)) * iso_w
                          if pos else 0.0)

    budget = (None if bool(_flag("MATCH_ALIGN_BUDGET_SCALES_WITH_CELLS", False))
              else int(P.MATCH_ALIGN_MAX_PAIR_EVALS))
    if budget is not None and int(budget_div) > 1:
        budget = max(int(_flag("MATCH_CHANNEL_MIN_PAIR_EVALS", 10000)),
                     int(budget) // int(budget_div))

    _saved = {}
    try:
        #: the channel is aligned on its OWN grid; the monolith's placement-side rescoring
        #: is not part of a per-channel alignment, and its strict guard would otherwise
        #: raise on the absent side.  Suspended here and restored in `finally`.
        _names = ["PLACEMENT_MATCHER_ENABLED", "PLACEMENT_MATCHER_STRICT"]
        if s6_features:
            # Learned edge weights enter as a normalized weighted relation average; this does
            # not alter the [0,1] range of relational agreement or the beta blend.
            _names.append("EDGE_MATCH_USE_CONFIDENCE")
        for _nm in _names:
            if hasattr(P, _nm):
                _saved[_nm] = getattr(P, _nm)
                setattr(P, _nm, True if (_nm == "EDGE_MATCH_USE_CONFIDENCE" and s6_features)
                        else False)
        al = global_consistency_alignment(
            na, nb, lambda u, v: 0.0,
            edges_a=edges_a, edges_b=edges_b,
            unmatched_cost=unmatched_cost,
            systematicity_weight=float(P.MATCH_SYSTEMATICITY_WEIGHT),
            rounds=int(P.MATCH_ALIGN_ROUNDS),
            max_pair_evals=budget,
            sim=cc,
            budget_refinement_only=bool(P.MATCH_ALIGN_BUDGET_REFINEMENT_ONLY),
            edge_similarity=edge_sim,
            anchors_a=getattr(sub_a, "anchor_of_node", None) or None,
            anchors_b=getattr(sub_b, "anchor_of_node", None) or None,
            edge_weight_fn=edge_weight_fn,
            edge_weight_fn_b=edge_weight_fn_b,
            pair_weight_fn=pair_weight_fn,
        )
    finally:
        for _nm, _v in _saved.items():
            setattr(P, _nm, _v)
    mapping = {int(u): int(v) for u, v in dict(al.mapping).items()}
    sc = channel_score(sub_a, sub_b, sigs_a, sigs_b, mapping, channel=channel,
                       grid=grid, node_chance=node_chance, tau_grid=tau_grid)
    sc["budget_exhausted"] = bool(al.budget_exhausted)
    sc["swap_evals"] = int(getattr(al, "swap_evals", 0))
    #: [M66 / Step 1] the swap-share diagnostics ride every channel record (and,
    #: through `_slim_seg`, every DEV/MV row): `swap_capped` is the SHARE cap
    #: truncating the candidate search -- a plain `max_pair_evals` exhaustion is
    #: `budget_exhausted`, never a capped swap search.
    sc["swap_capped"] = bool(getattr(al, "swap_capped", False))
    sc["swap_cand_total"] = int(getattr(al, "swap_cand_total", 0))
    sc["swap_cand_evaluated"] = int(getattr(al, "swap_cand_evaluated", 0))
    sc["node_coverage"] = float(al.node_coverage)
    sc["edge_coverage"] = float(al.edge_coverage())
    sc["rounds_used"] = int(al.rounds_used)
    sc["mapping"] = mapping
    try:
        sc["abstained_nodes"] = tuple(getattr(al, "abstained_nodes", ()) or ())
        sc["kept_distinct_nodes"] = tuple(getattr(al, "kept_distinct_nodes", ()) or ())
    except AttributeError:                                      # pragma: no cover
        sc["abstained_nodes"] = ()
        sc["kept_distinct_nodes"] = ()
    return sc


def align_channel_symmetric(sub_a: Any, sub_b: Any, sigs_a: Any, sigs_b: Any, channel: str,
                            *, node_chance: Optional[Mapping[Any, float]] = None,
                            images: Any = None, budget_div: int = 1) -> Dict[str, Any]:
    """Symmetric channel alignment: align A->B and B->A, keep the better channel score.

    This is the monolith's own symmetry rule (``joint_mcs`` retains the better of the two
    directional solves): the channel score is then symmetric in the two graphs, and the
    kept direction's mapping is inverted when the reverse direction won.  An empty channel
    on either side is detected once and returns the present-empty record.
    """
    fwd = align_channel(sub_a, sub_b, sigs_a, sigs_b, channel, node_chance=node_chance,
                        images=images, budget_div=budget_div)
    if fwd.get("empty"):
        return fwd
    img_r = ((images[1], images[0]) if (images is not None and len(images) == 2)
             else images)
    rev = align_channel(sub_b, sub_a, sigs_b, sigs_a, channel, node_chance=node_chance,
                        images=img_r, budget_div=budget_div)
    sf = fwd.get("score")
    sr = rev.get("score")
    if sr is not None and (sf is None or float(sr) > float(sf)):
        chosen = dict(rev)
        chosen["mapping"] = {int(v): int(u)
                             for u, v in (rev.get("mapping") or {}).items()}
        chosen["direction"] = "reverse"
        chosen["n_a"], chosen["n_b"] = rev.get("n_b"), rev.get("n_a")
    else:
        chosen = dict(fwd)
        chosen["direction"] = "forward"
    chosen["direction_scores"] = {"forward": sf, "reverse": sr}
    return chosen


def channel_score(sub_a: Any, sub_b: Any, sigs_a: Any, sigs_b: Any,
                  mapping: Mapping[int, int], *, channel: str = "",
                  grid: Any = None, node_chance: Optional[Mapping[Any, float]] = None,
                  edge_chance: Optional[Mapping[Any, Any]] = None,
                  tau_grid: Any = None) -> Dict[str, Any]:
    """The chance-corrected objective restricted to one channel's own node/edge sets.

    Mirrors `matching.objective.chance_corrected_objective`:
      node_query = sum over matched pairs with corrected > 0 of corrected / |A_c|,
      node_stored = same / |B_c|,
      edge = min(1, credit / max(mass_a, mass_b)),
      score = measured_mean(measured terms) in [0, 1]  (the channel's s_c)
      preclip = mean over the measured node sides of (sum of UNCLIPPED corrected values of
      matched pairs) / side node mass, in (-inf, 1] (the channel's x_c; can be negative).
    """
    import numpy as np
    from matching import objective as OBJ

    na = sorted(int(n) for n in sub_a.nodes)
    nb = sorted(int(n) for n in sub_b.nodes)
    out: Dict[str, Any] = {"channel": channel, "n_a": len(na), "n_b": len(nb),
                           "n_mapped": 0, "score": None, "preclip": None}
    if not na or not nb:
        return out
    ka = [(sigs_a.get(n) or (None,))[0] for n in na]
    kb = [(sigs_b.get(n) or (None,))[0] for n in nb]
    if grid is None:
        grid, _own_tau = _node_grid(sub_a, sub_b, na, nb, sigs_a, sigs_b, channel,
                                    return_tau=True)
        if tau_grid is None:
            tau_grid = _own_tau
    if node_chance is None:
        try:
            node_chance = OBJ.node_null_levels(ka, kb)
        except KeyError:
            #: a shared class the frozen per-class profile does not account for is
            #: UNCALIBRATED: it gets the documented sentinel null 1.0 (zero chance-corrected
            #: credit), never a fabricated baseline.  The profile's own uncalibrated classes
            #: already come back with this value; only an undeclared class lands here.
            node_chance = {str(k): 1.0 for k in sorted(set(ka) & set(kb))}
    #: [M70 / Phase 0] `tau_grid` is None unless the FE transform ran (or the caller
    #: handed one with its grid); with it, chance is tau-mapped per cell -> at-chance
    #: earns exactly 0.0.  None keeps the shipped Stage-5 arithmetic byte-for-byte.
    cc = OBJ.corrected_grid(grid, ka, kb, node_chance, tau_grid=tau_grid)
    ug = OBJ.unclipped_corrected_grid(grid, ka, kb, node_chance, tau_grid=tau_grid)
    if bool(_flag("MATCH_S6_FEATURE_EVIDENCE", False)):
        from matching.feature_evidence import load_feature_evidence_profile
        prof = load_feature_evidence_profile()
        wa_pair = np.asarray([prof.node_weight(channel, (sigs_a.get(n) or (None, None))[1],
                                                broad_key=str(k)) for n, k in zip(na, ka)])
        wb_pair = np.asarray([prof.node_weight(channel, (sigs_b.get(n) or (None, None))[1],
                                                broad_key=str(k)) for n, k in zip(nb, kb)])
        #: [M66 / B1] fixed reference (1.0): min(wA, wB) with no max(A, B) shrink, the
        #: exact factor `align_channel` scales the solver grid by (A3 coherence).
        pair_w = np.minimum(wa_pair[:, None], wb_pair[None, :])
        cc = cc * pair_w
        ug = ug * pair_w
    ia = {n: i for i, n in enumerate(na)}
    ib = {n: j for j, n in enumerate(nb)}
    node_credit = 0.0
    raw_sum = 0.0
    n_raw = 0
    kept: Dict[int, int] = {}
    for u, v in sorted(mapping.items()):
        u, v = int(u), int(v)
        if u not in ia or v not in ib:
            continue
        val = float(cc[ia[u], ib[v]])
        if val > 0.0:
            kept[u] = v
            node_credit += val
        rv = float(ug[ia[u], ib[v]])
        if math.isfinite(rv):
            raw_sum += rv
            n_raw += 1
    if edge_chance is None:
        edge_chance = OBJ.edge_chance_levels(sub_a, sub_b)
    from core.types import UNDIRECTED_EDGE_TYPES
    from matching import joint_mcs as J
    weighted_nodes = bool(_flag("MATCH_S6_FEATURE_EVIDENCE", False))
    if weighted_nodes:
        from matching.feature_evidence import load_feature_evidence_profile
        prof = load_feature_evidence_profile()
        from matching.objective import _edge_type_key, chargeable_types
        charge = chargeable_types(edge_chance)
        edge_weights_a = {tuple(e): _s6_edge_weight(prof, channel, sub_a, e[0], e[1], e[2], sigs_a)
                          for e in sub_a.edges if _edge_type_key(e[2]) in charge}
        edge_weights_b = {
            ((min(e[0], e[1]), max(e[0], e[1]), e[2]) if e[2] in UNDIRECTED_EDGE_TYPES
             else tuple(e)): _s6_edge_weight(prof, channel, sub_b, e[0], e[1], e[2], sigs_b)
            for e in sub_b.edges if _edge_type_key(e[2]) in charge}
        #: [M66 / B1] FIXED reference: masses are the raw learned weights, comparable
        #: across candidates (the edge term credit/max(mass_a, mass_b) is scale-invariant,
        #: so the score value is unchanged; only the reported masses stop drifting).
        edge_scale = 1.0
        mass_a = math.fsum(w / edge_scale for w in edge_weights_a.values())
        mass_b = math.fsum(w / edge_scale for w in edge_weights_b.values())
        b_und_score = {(min(x, y), max(x, y), et) for x, y, et in sub_b.edges
                       if et in UNDIRECTED_EDGE_TYPES}
        b_dir_score = {(x, y, et) for x, y, et in sub_b.edges
                       if et not in UNDIRECTED_EDGE_TYPES}
        e_credit = 0.0
        for (x, y, et), wa_edge in edge_weights_a.items():
            u, v = kept.get(int(x)), kept.get(int(y))
            if u is None or v is None:
                continue
            target = ((min(u, v), max(u, v), et) if et in UNDIRECTED_EDGE_TYPES
                      else (u, v, et))
            present = (target in b_und_score if et in UNDIRECTED_EDGE_TYPES
                       else target in b_dir_score)
            if not present:
                continue
            got = J.edge_pair_credit(sub_a, sub_b, int(x), int(y), int(u), int(v), et)
            ch = edge_chance.get(_edge_type_key(et))
            if got is None or ch is None or float(ch) >= 1.0 - OBJ._ONE_EPS:
                continue
            wb_edge = edge_weights_b.get(tuple(target), wa_edge)
            e_credit += OBJ.corrected_credit(float(got), ch) * min(wa_edge, wb_edge) / edge_scale
    else:
        e = OBJ.edge_credit_and_mass(sub_a, sub_b, kept, edge_chance)
        e_credit, mass_a, mass_b = float(e["credit"]), int(e["mass_a"]), int(e["mass_b"])
    if weighted_nodes:
        from matching.feature_evidence import load_feature_evidence_profile
        prof = load_feature_evidence_profile()
        wa = [prof.node_weight(channel, (sigs_a.get(n) or (None, None))[1],
                               broad_key=str(k)) for n, k in zip(na, ka)]
        wb = [prof.node_weight(channel, (sigs_b.get(n) or (None, None))[1],
                               broad_key=str(k)) for n, k in zip(nb, kb)]
        #: [M66 / B1 + A8] the masses ARE the divisors the terms below divide by, on
        #: the fixed reference scale -- reported verbatim in `mass_a` / `mass_b`.
        node_mass_a, node_mass_b = math.fsum(wa), math.fsum(wb)
    else:
        node_mass_a, node_mass_b = float(len(na)), float(len(nb))
    edge_term = (max(0.0, min(e_credit / max(mass_a, mass_b), 1.0))
                 if weighted_nodes and max(mass_a, mass_b) > 0 else
                 (None if weighted_nodes else OBJ.edge_coverage(e_credit, mass_a, mass_b)))
    if weighted_nodes and max(mass_a, mass_b) <= 0:
        edge_term = None
    terms: List[Optional[float]] = [
        node_credit / node_mass_a, node_credit / node_mass_b, edge_term,
    ]
    score = OBJ.measured_mean(terms)
    #: THE PRE-CLIP READING OF THE SAME SCORE.  Every term is the same arithmetic with the
    #: chance correction NOT clipped at zero: node terms use the sum of unclipped corrected
    #: values (`unclipped_corrected_grid`, NaN on cross-class / no-null cells dropped), the
    #: edge term uses the unclipped corrected credit `(raw - ch)/(1 - ch)` of the preserved
    #: chargeable edges.  The mean of the measured terms can be NEGATIVE when the alignment
    #: sits below the unrelated-pair null -- that is what `negative_evidence` reads.
    from core.types import UNDIRECTED_EDGE_TYPES
    from matching.objective import _edge_type_key, chargeable_types
    from matching.joint_mcs import edge_key, edge_pair_credit
    charge = chargeable_types(edge_chance)
    b_und = {(min(x, y), max(x, y), et) for x, y, et in sub_b.edges
             if et in UNDIRECTED_EDGE_TYPES}
    b_dir = {(x, y, et) for x, y, et in sub_b.edges if et not in UNDIRECTED_EDGE_TYPES}
    raw_edge_sum = 0.0
    #: [M64 / STAGE 4.1 fix 1.4b] THE PRE-CLIP EDGE SUM READS THE FULL MAPPING.  The node
    #: pre-clip sum (`raw_sum`) already reads every mapped pair (clipped or not), but the
    #: edge pre-clip sum looked the endpoints up in `kept` -- the mapping restricted to
    #: pairs whose CLIPPED node credit was > 0 -- so a matched pair that the clip zeroed
    #: was skipped here too and its preserved edges never entered `raw_edge_sum`.  The
    #: pre-clip value is the un-clipped reading of the same score: it must read the same
    #: aligned mapping the node term reads.
    for x, y, et in sorted(sub_a.edges, key=edge_key):
        u, v = mapping.get(int(x)), mapping.get(int(y))
        if u is None or v is None:
            continue
        if et in UNDIRECTED_EDGE_TYPES:
            present = (min(u, v), max(u, v), et) in b_und
        else:
            present = (u, v, et) in b_dir
        if not present or _edge_type_key(et) not in charge:
            continue
        got = edge_pair_credit(sub_a, sub_b, int(x), int(y), int(u), int(v), et)
        if got is None:
            continue
        ch = edge_chance.get(_edge_type_key(et))
        if ch is None or float(ch) >= 1.0 - OBJ._ONE_EPS:
            continue
        raw_credit = (float(got) - float(ch)) / (1.0 - float(ch))
        if weighted_nodes:
            ea_key = (int(x), int(y), et)
            eb_key = ((min(u, v), max(u, v), et) if et in UNDIRECTED_EDGE_TYPES
                      else (int(u), int(v), et))
            wa_edge = edge_weights_a.get(ea_key, 0.0)
            wb_edge = edge_weights_b.get(eb_key, wa_edge)
            raw_edge_sum += raw_credit * min(wa_edge, wb_edge) / edge_scale
        else:
            raw_edge_sum += raw_credit
    #: edge term measured iff the clipped one was measured (same mass rule)
    pre_terms: List[Optional[float]] = []
    if n_raw > 0:
        pre_terms.append(raw_sum / node_mass_a)
        pre_terms.append(raw_sum / node_mass_b)
    if max(mass_a, mass_b) > 0:
        pre_terms.append(raw_edge_sum / float(max(mass_a, mass_b)))
    preclip = OBJ.measured_mean(pre_terms) if pre_terms else None
    out.update({
        "score": float(max(0.0, min(1.0, score))),
        "preclip": (None if preclip is None else float(preclip)),
        "node_credit": float(node_credit), "edge_credit": float(e_credit),
        "mass_a": (float(node_mass_a) if weighted_nodes else int(len(na))),
        "mass_b": (float(node_mass_b) if weighted_nodes else int(len(nb))),
        "edge_mass_a": (float(mass_a) if weighted_nodes else int(mass_a)),
        "edge_mass_b": (float(mass_b) if weighted_nodes else int(mass_b)),
        "n_mapped": int(len(kept)), "n_matched_pairs": int(len(mapping)),
        "measured_terms": int(len([t for t in terms if t is not None])),
    })
    return out


# ---------------------------------------------------------------------------------------------
# the channel null profile (reserved reference objects only)
# ---------------------------------------------------------------------------------------------
CHANNEL_NULL_SCHEMA = "m64-channel-null-v1"


def s6_score_changing_enabled() -> bool:
    """True when a Stage 6 arm changes the per-channel scores the nulls are means of.

    [M66 / B5] `MATCH_S6_FEATURE_EVIDENCE` (learned tolerances/weights in the grid and
    score) and the dedicated swap counter with a positive share (different aligner
    mappings) both move channel scores and therefore REQUIRE the S6 null profile.
    The cohort switches re-fuse already-scored channels and do not change s_c.
    """
    try:
        import parameters as _P
        if bool(getattr(_P, "MATCH_S6_FEATURE_EVIDENCE", False)):
            return True
        return (bool(getattr(_P, "MATCH_S6_SWAP_COUNTER", False))
                and float(getattr(_P, "MATCH_S6_SWAP_BUDGET_SHARE", 0.0) or 0.0) > 0.0)
    except Exception:                                          # pragma: no cover - defensive
        return False


def s6_probe_nulls_allowed() -> bool:
    """The EXPLICIT probe-only escape hatch for borrowing lower-stage nulls (B5)."""
    import os
    return str(os.environ.get("MATCH_S6_PROBE_ALLOW_BASE_NULLS", "") or "").strip() \
        .lower() not in ("", "0", "false", "off")


def channel_null_profile_path():
    """The channel null profile: the shipped file, or the MATCH_CHANNEL_NULL_PROFILE override.

    The override is read from the ENVIRONMENT, not from the parameter table: it is a file
    pointer, not a switch that changes any measurement, so it must not fold into the
    provenance digest.

    [M65 / STAGE 5] THE STAGE 5 PROFILE.  The Stage 5 aligner switch
    (`MATCH_S5_SWAP_BUDGET_SHARE > 0`) changes the per-channel scores the nulls are means of,
    so it gets a SEPARATE profile (`channel_null_profile_s5.json`) calibrated under that
    switch on the same 16 reserved objects; Stage 4's frozen `channel_null_profile.json` is
    never rewritten.  With the Stage 5 switch OFF (the default) the Stage 4 path is returned
    exactly as before, and `MATCH_CHANNEL_NULL_PROFILE` still overrides both.
    """
    import os
    from pathlib import Path
    override = str(os.environ.get("MATCH_CHANNEL_NULL_PROFILE", "") or "")
    base = Path(__file__).with_name("channel_null_profile.json")
    try:
        import parameters as _P
        _share = float(getattr(_P, "MATCH_S5_SWAP_BUDGET_SHARE", 0.0) or 0.0)
    except Exception:                                          # pragma: no cover - defensive
        _share = 0.0
    try:
        _s6_feature = bool(getattr(_P, "MATCH_S6_FEATURE_EVIDENCE", False))
        _s6_swap = (bool(getattr(_P, "MATCH_S6_SWAP_COUNTER", False))
                    and float(getattr(_P, "MATCH_S6_SWAP_BUDGET_SHARE", 0.0) or 0.0) > 0.0)
    except Exception:                                          # pragma: no cover - defensive
        _s6_feature = _s6_swap = False
    if _s6_feature or _s6_swap:
        #: [M66 / B5] FAIL CLOSED.  A score-changing S6 arm can never silently borrow a
        #: lower-stage null profile: the env override is honoured only when it points at
        #: the dedicated S6 file or the EXPLICIT probe-only flag
        #: `MATCH_S6_PROBE_ALLOW_BASE_NULLS` is set; otherwise this raises instead of
        #: returning a path whose nulls were calibrated for different scores.
        if override:
            if (s6_probe_nulls_allowed()
                    or Path(override).name == "channel_null_profile_s6.json"):
                return Path(override)
            raise ValueError(
                "Stage 6 score-changing arm is ON and MATCH_CHANNEL_NULL_PROFILE=%r "
                "would borrow a lower-stage null profile; point it at "
                "channel_null_profile_s6.json or set MATCH_S6_PROBE_ALLOW_BASE_NULLS=1 "
                "for a probe-only run" % override)
        #: Missing S6 calibration must fail closed in the loader (FileNotFoundError),
        #: never a silent reuse of the Stage 4/5 nulls against S6 scores.
        return Path(__file__).with_name("channel_null_profile_s6.json")
    if override:
        return Path(override)
    if _share > 0.0:
        #: the S5 path is returned whether or not the file exists: a missing S5 profile is a
        #: wiring error (the loader raises FileNotFoundError), NEVER a silent reuse of the
        #: Stage 4 nulls against scores the Stage 5 aligner produced.
        return Path(__file__).with_name("channel_null_profile_s5.json")
    return base


_PROFILE_CACHE: Dict[str, Any] = {}


def load_channel_null_profile(path: Optional[Any] = None) -> Dict[str, Any]:
    """Load the reserved-reference channel null profile.  A missing file is a wiring error,
    never a fabricated null (raises FileNotFoundError).  A profile with the wrong schema or
    missing keys is refused rather than silently defaulted."""
    import json
    import os
    from pathlib import Path
    p = Path(path) if path is not None else channel_null_profile_path()
    try:
        stamp = (str(p.resolve()), os.stat(p).st_mtime_ns)
    except OSError as exc:
        raise FileNotFoundError("channel null profile not found: %s (%s)" % (p, exc))
    hit = _PROFILE_CACHE.get("entry")
    if hit is not None and hit[0] == stamp:
        return hit[1]
    with open(p, encoding="utf-8") as fh:
        prof = json.load(fh)
    if prof.get("schema") != CHANNEL_NULL_SCHEMA:
        raise ValueError("unsupported channel null schema in %s: %r"
                         % (p, prof.get("schema")))
    if s6_score_changing_enabled() and not s6_probe_nulls_allowed():
        #: [M66 / B5] an S6 arm may only read a profile that DECLARES itself Stage 6:
        #: copying the frozen S5 file under the S6 name (or pointing the env override
        #: at it) is refused instead of silently calibrating against wrong scores.
        if prof.get("stage") != "m66-s6":
            raise ValueError(
                "Stage 6 score-changing arm is ON but %s declares stage=%r, not "
                "'m66-s6'; refusing to score S6 arms against a lower-stage null "
                "profile (set MATCH_S6_PROBE_ALLOW_BASE_NULLS=1 for a probe-only "
                "run)" % (p, prof.get("stage")))
    vals = prof.get("null_by_channel")
    counts = prof.get("samples_by_channel")
    uncal = prof.get("uncalibrated_channels", [])
    if (not isinstance(vals, dict) or not isinstance(counts, dict) or not vals
            or not isinstance(uncal, list)):
        raise ValueError("incomplete channel null profile: %s" % p)
    if set(counts) != set(vals) | set(uncal):
        raise ValueError("channel null sample counts must cover exactly calibrated + "
                         "uncalibrated channels: %s" % p)
    for ch, v in vals.items():
        if ch not in CHANNELS:
            raise ValueError("unknown channel %r in null profile %s" % (ch, p))
        if not 0.0 <= float(v) < 1.0:
            raise ValueError("invalid channel null for %s: %r" % (ch, v))
        if int(counts.get(ch, 0)) <= 0:
            raise ValueError("no calibration observations for channel %s" % ch)
    for ch in uncal:
        if int(counts.get(ch, 0)) != 0:
            raise ValueError("uncalibrated channel %s has nonzero sample count" % ch)
    #: [M64 / STAGE 4.1 fix 1.5] OPTIONAL COLOUR-LAB CHANNEL NULLS.  When present they
    #: must be plain numbers in [0,1) (or a mapping whose COLOUR entry is), never a
    #: malformed value that would silently become a fabricated baseline.
    for key in ("null_colour_lab", "raw_null_colour_lab"):
        if key in prof and prof[key] is not None:
            v = prof[key]
            if isinstance(v, Mapping):
                v = v.get("COLOUR")
            if not (isinstance(v, (int, float)) and 0.0 <= float(v) < 1.0):
                raise ValueError("invalid %s in channel null profile %s: %r" % (key, p, prof[key]))
    _PROFILE_CACHE["entry"] = (stamp, prof)
    return prof


def _colour_lab_override(prof: Mapping[str, Any], key: str) -> Optional[float]:
    """The COLOUR-channel null calibrated under MATCH_CHANNEL_COLOUR_LAB=True, if the
    profile carries one (a float or a {"COLOUR": value} mapping).  The raw-CIELAB grid
    is a different COLOUR kernel, so the kernel-calibrated COLOUR null must never be
    applied to it -- and this is only used when the switch is on."""
    v = prof.get(key)
    if isinstance(v, Mapping):
        v = v.get("COLOUR")
    if v is None:
        return None
    return float(v)


def channel_nulls(profile: Optional[Mapping[str, Any]] = None) -> Dict[str, float]:
    """channel -> its null mu_c from the profile (uncalibrated -> sentinel 1.0).

    [M64 / STAGE 4.1 fix 1.5] When `MATCH_CHANNEL_COLOUR_LAB` is ON the COLOUR channel is
    scored on the raw-CIELAB grid (a different kernel), so its null comes from
    `null_colour_lab` (calibrated on the same reserved pairs with the flag ON); if the
    profile has no lab null the kernel null is NOT silently reused for the lab grid."
    """
    prof = dict(profile) if profile is not None else load_channel_null_profile()
    vals = prof.get("null_by_channel") or {}
    uncal = set(prof.get("uncalibrated_channels") or ())
    out: Dict[str, float] = {}
    for ch in CHANNELS:
        if ch in vals:
            out[ch] = float(vals[ch])
        elif ch in uncal:
            out[ch] = 1.0
        else:
            raise KeyError("channel null profile lacks channel %r" % (ch,))
    if colour_lab_enabled():
        lab = _colour_lab_override(prof, "null_colour_lab")
        if lab is not None:
            out["COLOUR"] = lab
        elif "COLOUR" in out:
            #: never evaluate the lab kernel against the kernel-calibrated null
            out["COLOUR"] = 1.0
    return out


def channel_raw_nulls(profile: Optional[Mapping[str, Any]] = None) -> Dict[str, float]:
    """channel -> the null of the UNCLIPPED (pre-clip) score.  When the profile carries
    `raw_null_by_channel` (the mean pre-clip value on the unrelated pairs) that is used;
    otherwise the clipped null stands in (same units, the conservative reading)."""
    prof = dict(profile) if profile is not None else load_channel_null_profile()
    raw = prof.get("raw_null_by_channel")
    if isinstance(raw, dict) and set(CHANNELS) <= set(raw) | set(prof.get("uncalibrated_channels") or ()):
        out = {ch: float(raw[ch]) for ch in CHANNELS if ch in raw}
    else:
        out = channel_nulls(prof)
    if colour_lab_enabled():
        lab_raw = _colour_lab_override(prof, "raw_null_colour_lab")
        if lab_raw is not None:
            out["COLOUR"] = lab_raw
        elif "COLOUR" in out:
            out["COLOUR"] = 1.0
    return out


# ---------------------------------------------------------------------------------------------
# fused pair score, the cohort contrast, the multi-view wrapper
# ---------------------------------------------------------------------------------------------
def fused_pair_score(channel_results: Mapping[str, Mapping[str, Any]],
                     sub_a: Optional[Mapping[str, Any]] = None,
                     sub_b: Optional[Mapping[str, Any]] = None,
                     *, nulls: Optional[Mapping[str, float]] = None,
                     raw_nulls: Optional[Mapping[str, float]] = None,
                     bind: Optional[Mapping[str, Any]] = None,
                     priors: Optional[Mapping[str, float]] = None) -> Dict[str, Any]:
    """Fuse the four channel results into one pair score via `channel_fusion.pair_score`.

    ``channel_results`` maps channel -> the dict `align_channel` returned (or at least
    {"score", "preclip", "n_a", "n_b"}).  A channel with no nodes on either side has
    reliability 0.0 (absent); a present channel keeps reliability 1.0 even when its score is
    at/below the null (positive evidence then 0.0).  ``bind`` is the `bridge_kappa` record:
    when MATCH_CHANNEL_BINDING is on, eta = MATCH_CHANNEL_BINDING_WEIGHT and
    kappa_bind = bind["kappa"]; off, eta = 0.0 (factor 1.0).
    """
    from matching import channel_fusion as CF

    if ((nulls is not None or raw_nulls is not None)
            and s6_score_changing_enabled() and not s6_probe_nulls_allowed()):
        #: [M66 / B5] explicit `nulls=` must be the S6 profile's own values under an S6
        #: arm -- this is the bypass the audit found (a caller could hand the aligner S6
        #: scores and Stage 5 nulls in one call).  Probe runs opt out explicitly.
        def _mismatch(got, want):
            return [ch for ch in CHANNELS
                    if ch not in got or not math.isfinite(float(got[ch]))
                    or abs(float(got[ch]) - float(want[ch])) > 1e-12]
        if nulls is not None:
            bad = _mismatch(nulls, channel_nulls())
            if bad:
                raise ValueError(
                    "Stage 6 arm is ON but explicit nulls differ from "
                    "channel_null_profile_s6.json for %s; refusing (set "
                    "MATCH_S6_PROBE_ALLOW_BASE_NULLS=1 for a probe-only run)" % bad)
        if raw_nulls is not None:
            bad = _mismatch(raw_nulls, channel_raw_nulls())
            if bad:
                raise ValueError(
                    "Stage 6 arm is ON but explicit raw nulls differ from "
                    "channel_null_profile_s6.json for %s; refusing (set "
                    "MATCH_S6_PROBE_ALLOW_BASE_NULLS=1 for a probe-only run)" % bad)

    _prof = None
    if nulls is None or raw_nulls is None:
        _prof = load_channel_null_profile() if channel_null_profile_path().exists() else None
    if nulls is not None:
        nulls_ = dict(nulls)
    elif _prof is not None:
        nulls_ = channel_nulls(_prof)
    else:
        nulls_ = channel_nulls()
    fk = fusion_kwargs()
    _rel_on = channel_reliability_enabled()
    _rel_p = channel_reliability_params() if _rel_on else None
    rel: Dict[str, float] = {}
    scores: Dict[str, float] = {}
    preclip: Dict[str, float] = {}
    for ch in CHANNELS:
        r = channel_results.get(ch) or {}
        na = int(r.get("n_a", 0) or 0)
        nb = int(r.get("n_b", 0) or 0)
        present = bool(r.get("present", (na > 0 and nb > 0)))
        if present:
            scores[ch] = float(r.get("score") if r.get("score") is not None else 0.0)
            preclip[ch] = float(r.get("preclip") if r.get("preclip") is not None
                                else 0.0)
            if _rel_on:
                #: [M65 / STAGE 5] LABEL-FREE PER-PAIR RELIABILITY.  A present channel whose
                #: score is at/below its calibrated null (or only weakly above it) down-weights
                #: toward the floor instead of outvoting a clean stream at equal 1,1,1,1.  It
                #: reads only the channel's own score against its reserved null -- no labels,
                #: no fitted weights -- and the floor keeps a present channel in the fused
                #: denominators (reliability 0 stays reserved for ABSENT/unmeasured).
                _ev = CF.positive_evidence(scores[ch], float(nulls_.get(ch, 1.0)))
                rel[ch] = max(float(_rel_p["floor"]),
                              float(_ev) ** float(_rel_p["alpha"]))
            else:
                rel[ch] = 1.0
        else:
            rel[ch] = 0.0
            scores[ch] = 0.0
            preclip[ch] = 0.0
    eta = binding_weight() if binding_enabled() else 0.0
    kappa_bind = float(bind.get("kappa", 1.0)) if (bind is not None and eta > 0.0) else None
    if raw_nulls is not None:
        raw_ = dict(raw_nulls)
    elif _prof is not None:
        raw_ = channel_raw_nulls(_prof)
    else:
        raw_ = nulls_
    out = CF.pair_score(
        scores, nulls_, rel,
        preclip_scores=preclip, raw_nulls=raw_,
        weights=dict(priors) if priors is not None else channel_priors(),
        beta=fk["beta"], lam=fk["lam"], p=fk["p"], gamma=fk["gamma"],
        eta_bind=eta, kappa_bind=kappa_bind, delta=fk["delta"],
    )
    out["scores"] = scores
    out["preclip"] = preclip
    out["nulls"] = nulls_
    out["kappa_bind"] = (None if kappa_bind is None else kappa_bind)
    return out


def score_channel_pair(subgraph_a: Any, subgraph_b: Any, sigs_a: Any, sigs_b: Any,
                       *, images: Any = None, knn: bool = True,
                       dense_field: Optional[bool] = None,
                       nulls: Optional[Mapping[str, float]] = None,
                       raw_nulls: Optional[Mapping[str, float]] = None,
                       bind: bool = True) -> Dict[str, Any]:
    """Full Stage 3 pair score: partition -> channel subgraphs -> per-channel align -> fuse.

    Returns {"fused": pair_score record, "channels": channel -> align_channel record,
    "bridge": bridge_kappa record (None when ``bind`` is False), "presence": [...],
    "split_seconds": ...}.  ``fused["score"]`` is the pair's four-channel score.
    """
    import time as _t
    t0 = _t.perf_counter()
    img_a = images[0] if (images is not None and len(images) == 2) else None
    img_b = images[1] if (images is not None and len(images) == 2) else None
    ca = channel_subgraphs(subgraph_a, sigs_a, knn=knn, dense_field=dense_field, image=img_a)
    cb = channel_subgraphs(subgraph_b, sigs_b, knn=knn, dense_field=dense_field, image=img_b)
    t_part = _t.perf_counter() - t0
    present = channel_presence(ca, cb)
    n_present = sum(1 for ch in CHANNELS if present[ch]["present"])
    div = (n_present if (n_present > 1 and bool(_flag("MATCH_CHANNEL_BUDGET_DIVIDE", False)))
           else 1)
    results: Dict[str, Any] = {}
    t1 = _t.perf_counter()
    img_a = images[0] if (images is not None and len(images) == 2) else None
    img_b = images[1] if (images is not None and len(images) == 2) else None
    for ch in CHANNELS:
        results[ch] = align_channel_symmetric(ca[ch], cb[ch], sigs_a, sigs_b, ch,
                                              images=(img_a, img_b), budget_div=div)
    t_align = _t.perf_counter() - t1
    bind_rec = None
    if bind:
        ba = bridge_for(subgraph_a, sigs_a)
        bb = bridge_for(subgraph_b, sigs_b)
        merged: Dict[int, int] = {}
        for ch in CHANNELS:
            merged.update(results[ch].get("mapping") or {})
        bind_rec = bridge_kappa(merged, ba, subgraph_a, bb, subgraph_b)
    fused = fused_pair_score(results, ca, cb, nulls=nulls, raw_nulls=raw_nulls,
                             bind=bind_rec)
    return {"fused": fused, "channels": results, "bridge": bind_rec,
            "presence": present, "t_partition": round(t_part, 3),
            "t_align": round(t_align, 3)}


def cohort_refuse(candidate_results: Sequence[Mapping[str, Any]],
                  priors: Optional[Mapping[str, float]] = None) -> Dict[str, Any]:
    """The cohort contrast over one query's candidate cohort (channel_fusion.cohort_score).

    ``candidate_results`` is one entry per candidate carrying {"fused": fused_pair_score
    record}.  Returns channel_fusion.cohort_score's record: one weight vector w_tilde(Q)
    and per-candidate re-fused scores under that vector.  When MATCH_COHORT_CONTRAST is OFF,
    the per-candidate pair_score scores are returned unchanged with the priors as weights.
    """
    from matching import channel_fusion as CF

    fk = fusion_kwargs()
    pr = dict(priors) if priors is not None else channel_priors()
    import parameters as _P
    _s6_live = bool(getattr(_P, "MATCH_S6_COHORT_LIVE", False))
    _raw_evidence = bool(getattr(_P, "MATCH_S6_COHORT_RAW_EVIDENCE", False))
    gallery = []
    for c in candidate_results:
        f = c.get("fused") or c
        #: [M64 / STAGE 4.1 fix 1.2] pass the pair-level factors through to the cohort
        #: re-fusion: without them cohort contrast would wipe out the binding and
        #: negative-evidence (gamma) factors that `pair_score` already applied.
        entry = {"utilities": dict(f.get("utilities") or {}),
                 "reliabilities": dict(f.get("reliabilities") or {}),
                 "contradiction_factor": float(f.get("contradiction_factor", 1.0)),
                 "binding_factor": float(f.get("binding_factor", 1.0))}
        if "raw_utilities" in f:
            #: [M66 / B6] present-ness is preserved, never fabricated: raw-evidence mode
            #: (`channel_fusion.cohort_weights` / `cohort_score`) raises when the key is
            #: absent instead of silently falling back to the shrunk `utilities`.  The
            #: check lives there so it fires only when the cohort actually RUNS.
            entry["raw_utilities"] = dict(f.get("raw_utilities") or {})
        gallery.append(entry)
    if not (cohort_contrast_enabled() or _s6_live):
        return {"weights": {k: float(v) for k, v in pr.items()},
                "spread": {}, "active_channels": sorted(CHANNELS),
                "scores": [{"score": float((c.get("fused") or c).get("score", 0.0)),
                            "active_channels": list(CHANNELS)} for c in candidate_results],
                "applied": False}
    cg = cohort_gate_params()
    out = CF.cohort_score(gallery, pr, beta=fk["beta"], lam=fk["lam"], p=fk["p"],
                          signal_gate=cg["signal_gate"], shrink_floor=cg["shrink_floor"],
                          raw_evidence=_raw_evidence)
    out["applied"] = True
    return out



def cheap_view_rank(query_image: Any, view_images: Sequence[Any]) -> List[int]:
    """Indices of ``view_images`` ranked by a cheap colour-histogram similarity to
    ``query_image`` (best first, ties broken by index).

    [M66 / 2.3] THE COARSE CUE.  Pure image work on the already-loaded pixels: a
    per-channel Bhattacharyya coefficient over the 256-bin RGB histograms, averaged
    across channels.  No graph is built and no channel is aligned here -- that is the
    point of the prune.  Any unreadable image falls back to the identity order (the
    caller then scores every view: the score can only hold, never silently drop).
    """
    n = len(view_images)

    def _norm_hist(img: Any) -> Optional[List[float]]:
        try:
            hist = img.convert("RGB").histogram()
        except Exception:
            return None
        out: List[float] = []
        for c in range(3):
            seg = hist[c * 256:(c + 1) * 256]
            total = float(sum(seg)) or 1.0
            out.extend((v / total) for v in seg)
        return out

    q = _norm_hist(query_image)
    if q is None:
        return list(range(n))
    scores: List[Tuple[float, int]] = []
    for i, img in enumerate(view_images):
        h = _norm_hist(img)
        if h is None:
            scores.append((-1.0, i))
            continue
        coef = 0.0
        for c in range(3):
            base = c * 256
            s = 0.0
            for b in range(256):
                s += math.sqrt(max(0.0, q[base + b]) * max(0.0, h[base + b]))
            coef += s
        scores.append((coef / 3.0, i))
    scores.sort(key=lambda t: (-t[0], t[1]))
    return [i for _, i in scores]


def multiview_pair_score(query_graph: Any, query_sigs: Any, query_image: Any,
                         gallery_views: Sequence[Tuple[Any, Any, Any]], *,
                         nulls: Optional[Mapping[str, float]] = None,
                         raw_nulls: Optional[Mapping[str, float]] = None,
                         knn: bool = True,
                         dense_field: Optional[bool] = None,
                         bind: bool = True) -> Dict[str, Any]:
    """Score ONE gallery OBJECT from several stored views: max over views (post-fusion).

    ``gallery_views`` is [(subgraph, sigs, image), ...] for the object's stored views.  Every
    view goes through `score_channel_pair` (own partition, own channel alignments, own
    pair_score); the OBJECT's score is the MAX over views of the fused view score, and the
    chosen view is the argmax.  max_v is NEVER taken per channel before fusion.  With
    MATCH_MULTIVIEW OFF, only the first view is scored (the single-view path).

    [M64 / STAGE 4.1 fix 1.3] ``dense_field``, ``raw_nulls`` and ``bind`` are forwarded to
    `score_channel_pair` -- omitting them silently ran every view with the SURFACE
    ablation default and no raw nulls (so gamma/binding had nothing to read).
    """
    views = list(gallery_views)
    if not views:
        return {"score": 0.0, "view_index": None, "views": [], "applied": False}
    use = views if multiview_enabled() else views[:1]
    #: [M66 / 2.3] coarse-to-fine VIEW prune: rank the already-loaded stored views by
    #: the cheap histogram cue and score only the top MATCH_S6_PRUNE_VIEWS of them.
    #: `recs` stays parallel to the KEPT views, so `view_index` indexes `views` exactly
    #: as before; `pruned_from` records the original count for the speedup report.
    pruned_from = len(use)
    #: [M66 prune fix] `kept` maps each scored position back to the ORIGINAL index in
    #: `views` (None when nothing was pruned, i.e. identity).  `view_index` must always
    #: be that original index -- the docstring contract -- never the index inside the
    #: pruned `use` list.
    kept = None
    if (bool(_flag("MATCH_S6_PRUNE", False)) and len(use) > 1
            and int(_flag("MATCH_S6_PRUNE_VIEWS", 2)) < len(use)):
        k = max(1, int(_flag("MATCH_S6_PRUNE_VIEWS", 2)))
        order = cheap_view_rank(query_image, [img for _, _, img in use])
        kept = sorted(order[:k])
        use = [use[i] for i in kept]
    recs = []
    best_i = 0
    best = None
    for i, (sg, sigs, img) in enumerate(use):
        r = score_channel_pair(query_graph, sg, query_sigs, sigs,
                               images=(query_image, img), knn=knn, nulls=nulls,
                               raw_nulls=raw_nulls, dense_field=dense_field, bind=bind)
        recs.append(r)
        s = float(r["fused"]["score"])
        if best is None or s > best:
            best, best_i = s, (kept[i] if kept is not None else i)
    return {"score": float(best if best is not None else 0.0),
            "view_index": int(best_i), "views": recs,
            #: original-view indices parallel to `views`, so a caller indexing the rec
            #: list by `view_index` can still find the chosen record after a prune
            "view_indices": (list(kept) if kept is not None
                             else list(range(len(recs)))),
            "applied": bool(multiview_enabled()),
            "pruned_from": int(pruned_from), "views_scored": len(recs)}


def multiview_cohort_score(query_graph: Any, query_sigs: Any, query_image: Any,
                           gallery_objects_views: Sequence[Sequence[Tuple[Any, Any, Any]]],
                           *, nulls: Optional[Mapping[str, float]] = None,
                           raw_nulls: Optional[Mapping[str, float]] = None,
                           knn: bool = True,
                           dense_field: Optional[bool] = None,
                           bind: bool = True,
                           priors: Optional[Mapping[str, float]] = None
                           ) -> Dict[str, Any]:
    """OBJECT-level multi-view + cohort contrast in one call (the Stage 4 protocol).

    Two distinct levels, IN THIS ORDER, never fused into one:
      1. per gallery OBJECT G_i: POST-FUSION view selection
         `v*(G_i) = argmax_v S_pair(Q, G_v)` via `multiview_pair_score` -- the argmax is
         over the FUSED four-channel score, never a per-channel max_v;
      2. ONCE at object level: `cohort_refuse` over the chosen best-view fused records
         `{(G_i, v*(G_i))}` -- one cohort weight vector w_tilde(Q) shared by every object.

    ``gallery_objects_views[i]`` is [(subgraph, sigs, image), ...] for gallery object i.
    Returns {"objects": [...], "cohort": cohort_refuse record, "applied_multiview": bool}.
    Each object entry carries {"view_index", "pair_score", "record", "views"}:
    ``pair_score`` is the object's best-view fused score, ``record`` the chosen view's
    `score_channel_pair` record (so cohort and per-channel diagnostics can be read).
    """
    mv_on = bool(multiview_enabled())
    objects = []
    for i, views in enumerate(gallery_objects_views):
        mv = multiview_pair_score(query_graph, query_sigs, query_image, views,
                                  nulls=nulls, raw_nulls=raw_nulls, knn=knn,
                                  dense_field=dense_field, bind=bind)
        recs = mv.get("views") or []
        vi = mv.get("view_index")
        #: [M66 prune fix] `view_index` is the ORIGINAL view index; `recs` is parallel
        #: to the KEPT views (and to `view_indices`), so locate the chosen record by
        #: identity in that mapping instead of assuming the two index spaces match.
        pos = None
        if vi is not None:
            idx_map = mv.get("view_indices")
            if idx_map is not None and int(vi) in [int(x) for x in idx_map]:
                pos = [int(x) for x in idx_map].index(int(vi))
            elif 0 <= int(vi) < len(recs):
                pos = int(vi)
        chosen = recs[pos] if pos is not None else None
        objects.append({"object_index": int(i), "view_index": vi,
                        "pair_score": float(mv.get("score", 0.0)),
                        "record": chosen, "views": recs})
    cohort = cohort_refuse(
        [{"fused": o["record"]["fused"]} if o["record"] is not None
         #: [M66 / B6] an object with NO stored view contributes explicit empty maps
         #: (no active channels), never a bare score that raw-evidence mode would
         #: reject or that would inject phantom zeros into the cohort spread.
         else {"fused": {"score": 0.0, "utilities": {}, "raw_utilities": {},
                         "reliabilities": {}, "contradiction_factor": 1.0,
                         "binding_factor": 1.0}}
         for o in objects],
        priors=priors)
    for o, s in zip(objects, cohort.get("scores") or []):
        o["cohort_score"] = float(s.get("score", 0.0))
    return {"objects": objects, "cohort": cohort, "applied_multiview": mv_on}
