"""The CREDITED placement scorer, as the deployed matcher can actually use it.

Mission 8 credited one arm on a fresh pre-registered set: `P_plus_ctx`, existence
plus geometry with two fitted coefficients, scored against an ITERATED context,
blended with node similarity at a fixed weight.  What the matcher shipped before
was a different thing entirely -- a constant factor per ROW, which cannot reorder
the candidates within a row, so a node whose true partner sat one place down the
list could never be rescued.

This module turns the credited arm into a candidate-level re-scoring of the
matcher's seed matrix:

    for each row i (node u of side A):
        take the top CAND_CAP candidates by similarity  (the same population the
        harness scores -- the candidates a node would actually choose between)
        compute a context mapping N by row-wise argmax
        iterate it ITERS times, damped, refusing near-ties (truth-free)
        replace matrix[i][j] = (1 - BETA) * sim + BETA * term(u -> v, context)
        every other cell keeps its raw similarity

Everything is frozen: the coefficients, the densities, the caps, the iteration
constants and the weight all come from placement_frozen_params.json, which is
written from the Mission-8 FIT and cannot drift without this module refusing to
load.  Truth is never read here -- there is no truth argument to pass.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from collections import OrderedDict

_HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN_PATH = os.path.join(_HERE, "placement_frozen_params.json")
#: [M17 / O1] the refitted table; read only when `PLACEMENT_LLR_TABLE_M17` is on, so the
#: deployed default stays byte-identical.
FROZEN_PATH_M17 = os.path.join(_HERE, "placement_frozen_params_m17.json")
#: [M18 / O1] the pose-balanced, fine-fronted, exp-tailed table.  Read only when
#: `PLACEMENT_LLR_TABLE_M18` is on; the deployed default stays byte-identical.
FROZEN_PATH_M18 = os.path.join(_HERE, "placement_frozen_params_m18.json")

#: Counters for the loud-but-survivable production path.  A test or a harness can
#: read them; production logs them.
FAILURES: Dict[str, int] = {"rescored": 0, "raised": 0, "fell_back": 0, "skipped": 0,
                            "desc_capped": 0}

_BUNDLE: Optional[Dict[str, Any]] = None
#: set while a FIT-only candidate bundle is installed; production leaves it None
OVERRIDE: Optional[Dict[str, Any]] = None
_FIT = None
_PFIT = None


def active_path() -> str:
    """Which table this process reads.  Flag OFF (the default) is the deployed one."""
    import parameters as P
    p = str(getattr(P, "PLACEMENT_LLR_TABLE_PATH", "") or "")
    if p:
        return p
    if bool(getattr(P, "PLACEMENT_LLR_TABLE_M18", False)):
        return FROZEN_PATH_M18
    if bool(getattr(P, "PLACEMENT_LLR_TABLE_M17", False)):
        return FROZEN_PATH_M17
    return FROZEN_PATH


def apply_node_descriptor(matrix: Sequence[Sequence[float]],
                          nodes_a: Sequence[int], nodes_b: Sequence[int],
                          side_a: Any, side_b: Any,
                          k: Optional[int] = None, w: Optional[float] = None,
                          max_cells: Optional[int] = None) -> List[List[float]]:
    """[M19 / O1] Re-rank the head of every row with the CONFIGURATION descriptor.

    The signature similarity is gated by five quantised slots, so places that share a key
    are separated only by the graded population term -- measured rank-1 share at 15 deg:
    0.059.  The configuration descriptor (sorted log neighbour distances, sorted
    source-frame directions) is a per-node geometry: it needs no mapping, it is
    rotation-invariant by construction, and it is already what the bijection start scores.

    `rank_score = (1-w)*sim + w*config`.

    WHICH CELLS.  Blending only the top ``k`` would be wrong: a blended head value can fall
    below an UNBLENDED cell further down and the row's argmax would then be a cell that was
    never re-ranked.  So every cell whose raw similarity is at least ``(1-w) * s_k`` (the
    k-th best, attenuated) is blended, which is a superset of the head and exactly the band
    that can be affected.  The band is truncated at ``max_cells`` in descending similarity
    and every truncation is counted in ``FAILURES["desc_capped"]``.

    Flag OFF (the default) returns the matrix object it was given, untouched.

    WHERE IT RUNS.  `rescore_matrix` calls it first, so the deployed path
    (`alignment.global_consistency_alignment` -> `rescore_matrix`, i.e. any caller with
    `PLACEMENT_MATCHER_ENABLED` and both sides) applies the same blend the evaluation
    harness applies.  Mission 19 shipped it harness-side only; that is what Mission 20
    item 1 ported.
    """
    import parameters as P
    if not bool(getattr(P, "PLACEMENT_NODE_DESC", False)):
        return matrix
    from matching import placement_context as Ctx
    kk = int(getattr(P, "PLACEMENT_NODE_DESC_K", 24) if k is None else k)
    ww = float(getattr(P, "PLACEMENT_NODE_DESC_W", 0.5) if w is None else w)
    mc = int(getattr(P, "PLACEMENT_NODE_DESC_MAXCELLS", 96) if max_cells is None else max_cells)
    ww = min(max(ww, 0.0), 1.0)
    desc_q = {int(u): Ctx.config_descriptor(side_a, int(u)) for u in nodes_a}
    desc_r = {int(v): Ctx.config_descriptor(side_b, int(v)) for v in nodes_b}
    out: List[List[float]] = [list(r) for r in matrix]
    for i, u in enumerate(nodes_a):
        row = out[i]
        live = [(j, float(row[j])) for j in range(len(row)) if float(row[j]) > 0.0]
        if not live:
            continue
        live.sort(key=lambda t: (-t[1], int(nodes_b[t[0]])))
        s_k = live[min(kk, len(live)) - 1][1]
        thr = (1.0 - ww) * s_k
        # mc <= 0 means THE WHOLE ROW.  A band of only the head is NOT scale-consistent:
        # a head cell whose configuration is poor is attenuated to (1-w)*s, which a
        # low-similarity TAIL cell -- never blended, so never attenuated -- can outscore.
        # Blending every positive cell keeps one score scale; truncation is opt-in, bounded
        # and counted.
        band = [(j, s) for (j, s) in live if s >= thr] if mc > 0 else list(live)
        if mc > 0 and len(band) > mc:
            FAILURES["desc_capped"] = FAILURES.get("desc_capped", 0) + 1
            band = band[:mc]
        dq = desc_q.get(int(u))
        for (j, s) in band:
            c = Ctx.config_similarity(dq, desc_r.get(int(nodes_b[j])))
            row[j] = (1.0 - ww) * s + ww * c
    return out


def apply_node_colour(matrix: Sequence[Sequence[float]],
                      nodes_a: Sequence[int], nodes_b: Sequence[int],
                      side_a: Any, side_b: Any, img_a: Any, img_b: Any,
                      w: Optional[float] = None,
                      w_cfg: Optional[float] = None) -> List[List[float]]:
    """[M30 / A2] THE COLOUR TERM.  Three terms, exactly as committed before the read:

        sim' = (1 - w_cfg - w_col) * sim  +  w_cfg * config  +  w_col * colour

    `w_cfg` is the shipped configuration weight (PLACEMENT_NODE_DESC_W, 0.25 in the bundle) and is
    HELD; `w_col` is PLACEMENT_NODE_COLOUR_W (0.10), which the mission caps at 0.15.  The colour of
    a node is the M28 place content: six CIELAB ring means at the node's own frame (position from
    the anchor, scale from the side), compared by cosine.  A node without a frame or a side scale
    has no colour; on those cells the weight stays with the two-term blend (the mask is reported,
    never assumed).

    Applied at the SAME point as the configuration term -- inside `rescore_matrix`, before
    `top_candidates` -- so the candidate cap and the context see the same population as before.

    Flag OFF (the default) returns the matrix object it was given, untouched; `w = 0` is the same
    as off.  Both are tested to be byte-identical to the deployed score.
    """
    import parameters as P
    if not bool(getattr(P, "PLACEMENT_NODE_COLOUR", False)):
        return matrix
    ww = float(getattr(P, "PLACEMENT_NODE_COLOUR_W", 0.10) if w is None else w)
    if ww <= 0.0:
        return matrix
    # [M31] the COMPOSITION fix.  M30 read `PLACEMENT_NODE_DESC_W` (default 0.5) as `w_cfg` even
    # when the configuration term was OFF, so at w_col = 0.10 the code computed
    # 0.4 * sim + 0.1 * colour -- a 80/20 mixture that rescales the incumbent -- while the stated
    # equation was a 90/10 supplement.  `w_cfg` is now what it says: the weight of a term that is
    # actually in the matrix, zero when that term is not.  The supplement form is then
    #     sim' = (1 - w_col) * matrix + w_col * colour
    # which is the stated equation when the descriptor term is on (matrix already carries it) and
    # reduces to the deployed score exactly at w_col = 0 either way.
    desc_on = bool(getattr(P, "PLACEMENT_NODE_DESC", False))
    wc = float((getattr(P, "PLACEMENT_NODE_DESC_W", 0.25) if w_cfg is None else w_cfg)
               if desc_on else 0.0)
    if ww + wc > 1.0:
        FAILURES["colour_weight_refused"] = FAILURES.get("colour_weight_refused", 0) + 1
        raise ValueError("PLACEMENT_NODE_COLOUR_W %r + descriptor weight %r exceeds 1.0"
                         % (ww, wc))
    from matching import placement_content as PC
    fa = _node_colour(img_a, nodes_a, side_a)
    fb = _node_colour(img_b, nodes_b, side_b)
    out: List[List[float]] = [list(r) for r in matrix]
    used = 0
    for i, u in enumerate(nodes_a):
        ca = fa.get(int(u))
        if ca is None:
            continue
        row = out[i]
        for j, v in enumerate(nodes_b):
            cb = fb.get(int(v))
            if cb is None or float(row[j]) <= 0.0:
                continue
            cos = _colour_sim(ca, cb)
            row[j] = (1.0 - ww) * float(row[j]) + ww * cos
            used += 1
    FAILURES["colour_cells"] = FAILURES.get("colour_cells", 0) + used
    return out


#: [M30] one colour vector per (side, node).  The vectors depend on the side alone, but the
#: blend is asked for them once per PAIR -- that is the same 1,600 ring evaluations redone for
#: every candidate.  Measured on the A3 cell: a blended pair cost 58 s against 25 s for the
#: shipped score, i.e. 57 % of the read was this recomputation.  Cached per side (the LRU holds
#: the side itself, so `id()` cannot be reused while an entry lives).
_COLOUR_CACHE: "OrderedDict[int, Tuple[Any, Dict[int, np.ndarray]]]" = OrderedDict()
_COLOUR_CACHE_MAX = 6
_COLOUR_STATS = {"hits": 0, "misses": 0}


def _colour_sim(ca: np.ndarray, cb: np.ndarray) -> float:
    """One node pair's colour similarity via `PC.similarity_lab` -- NOT the
    L*-swamping `np.dot` cosine.

    [M64 / PHASE 2R.1] The shipped colour term scored the unit-normalised ring
    vectors with `np.dot`.  Because the ring vector is (L/100, a/128, b/128) and
    L is 0.4-1.0 while a, b sit near 0.05, the unit vector's DIRECTION is almost
    entirely lightness: every pair's cosine pins at >= 0.998 and the channel
    ranks on the fourth decimal.  M32 fixed this in `PC.d2`/`PC.similarity_lab`
    (a real distance with a lightness weight `lam_L`); this helper is the
    matcher's call to that fixed kernel.  The sigma is the deterministic
    label-free constant `PLACEMENT_NODE_COLOUR_SIGMA` (computed over the 16
    reserved reference objects), never fitted on DEV/CONFIRM.
    """
    import parameters as P
    from matching import placement_content as PC
    _sig = float(getattr(P, "PLACEMENT_NODE_COLOUR_SIGMA", 0.31561305491994285))
    _lam = float(getattr(P, "PLACEMENT_NODE_COLOUR_LAM_L", 0.0))
    return float(PC.similarity_lab(ca[None, :], cb[None, :], _sig, _lam)[0, 0])


def _side_colour(img: Any, side: Any) -> Dict[int, np.ndarray]:
    """Every node of ``side`` that has a frame and a scale -> its raw CIELAB-ring vector."""
    from matching import placement_content as PC
    if img is None:
        return {}
    key = id(side)
    hit = _COLOUR_CACHE.get(key)
    if hit is not None and hit[0] is side:
        _COLOUR_CACHE.move_to_end(key)
        _COLOUR_STATS["hits"] += 1
        return hit[1]
    sp = getattr(side, "spacing_by_node", None) or {}
    #: [D13] look up each node's place by ID from place_of_node.  The old code zipped
    #: side.nodes (ALL nodes) with side.places (ANCHORED nodes only) by index, which shifted
    #: coordinates onto the wrong node IDs whenever any node lacked an anchor.
    place_map = getattr(side, "place_of_node", None) or {}
    ids_all = list(getattr(side, "nodes", ()) or ())
    places: List[Dict[str, Any]] = []
    ids: List[int] = []
    for u in ids_all:
        v = place_map.get(int(u))
        if v is None:
            continue
        s = sp.get(int(u)) if hasattr(sp, "get") else None
        if v is None or len(v) < 2 or s is None:
            continue
        if not np.isfinite(float(s)) or float(s) <= 0.0:
            continue
        ids.append(int(u))
        places.append({"x": float(v[0]), "y": float(v[1]), "s": float(s), "theta": None})
    if not places:
        _COLOUR_CACHE[key] = (side, {})
        _COLOUR_STATS["misses"] += 1
        return {}
    # [M64 / PHASE 2R.1] THE VECTOR THIS CACHE STORES IS THE RAW RING VECTOR, NOT
    # A UNIT VECTOR.  `PC.features` returns the ring means RAW (M32: (L/100, a/128,
    # b/128) per ring).  The shipped cache normalised them and the blend scored with
    # `np.dot` -- the L*-swamping defect: the unit vector's direction is almost
    # entirely lightness, so every pair's cosine pinned at >= 0.998.  M32 fixed the
    # kernel (`PC.d2`/`PC.similarity_lab`); the matcher now stores the RAW vector and
    # scores with `_colour_sim` (PC.similarity_lab), so the distance -- not the
    # lightness-dominated direction -- carries the signal.  The OFF path
    # (PLACEMENT_NODE_COLOUR = False) never enters this cache, so it is unchanged.
    f = PC.features(img, places)
    feats = {u: f[i] for i, u in enumerate(ids)}
    _COLOUR_CACHE[key] = (side, feats)
    _COLOUR_STATS["misses"] += 1
    while len(_COLOUR_CACHE) > _COLOUR_CACHE_MAX:
        _COLOUR_CACHE.popitem(last=False)
    return feats


def _node_colour(img: Any, nodes: Sequence[int], side: Any) -> Dict[int, np.ndarray]:
    """The raw CIELAB-ring vector of every requested node (one pass per side, cached)."""
    if img is None:
        return {}
    feats = _side_colour(img, side)
    if not feats:
        return {}
    return {int(u): feats[int(u)] for u in nodes if int(u) in feats}


def _legacy_node_colour(img: Any, nodes: Sequence[int], side: Any) -> Dict[int, np.ndarray]:
    """The uncached computation, kept for the identity test that pins the cache to it."""
    from matching import placement_content as PC
    if img is None:
        return {}
    sp = getattr(side, "spacing_by_node", None) or {}
    # `Side.places` is a tuple of (x, y) ALIGNED WITH `Side.nodes`; the scale is per node.
    frames = getattr(side, "places", ()) or ()
    ids_all = list(getattr(side, "nodes", ()) or ())
    xy: Dict[int, Tuple[float, float]] = {}
    for i, u in enumerate(ids_all):
        if i < len(frames):
            v = frames[i]
            if v is not None and len(v) >= 2:
                xy[int(u)] = (float(v[0]), float(v[1]))
    places: List[Dict[str, Any]] = []
    ids: List[int] = []
    for u in nodes:
        p = xy.get(int(u))
        s = sp.get(int(u)) if hasattr(sp, "get") else None
        if p is None or s is None or not np.isfinite(float(s)) or float(s) <= 0.0:
            continue
        ids.append(int(u))
        places.append({"x": float(p[0]), "y": float(p[1]), "s": float(s), "theta": None})
    if not places:
        return {}
    # [M64 / PHASE 2R.1] RAW ring vector (see _side_colour): the legacy path must
    # agree with the cache, and both now store raw features scored by _colour_sim.
    f = PC.features(img, places)
    return {u: f[i] for i, u in enumerate(ids)}


def _frame_of(side: Any, u: int):
    """The node's (x, y), from whatever the side carries."""
    for name in ("anchor_of_node", "anchors", "positions", "pos_of_node"):
        d = getattr(side, name, None)
        if isinstance(d, dict) and u in d:
            v = d[u]
            if v is not None and len(v) >= 2:
                return float(v[0]), float(v[1])
    return None


def adaptive_cap(base: int, row_size: int, k: Optional[float] = None,
                 cap_max: Optional[int] = None) -> int:
    """[M19 / O2] `clamp(round(k * row_size), base, cap_max)` -- monotone in the row size."""
    import parameters as P
    kk = float(getattr(P, "PLACEMENT_CAP_ADAPTIVE_K", 0.125) if k is None else k)
    cm = int(getattr(P, "PLACEMENT_CAP_ADAPTIVE_MAX", 64) if cap_max is None else cap_max)
    want = int(round(kk * max(int(row_size), 1)))
    return int(min(max(want, int(base)), max(int(base), cm)))


def top_candidates_dedup(matrix: Sequence[Sequence[float]],
                         nodes_b: Sequence[int], base: int,
                         keys_b: Optional[Sequence[Any]] = None
                         ) -> List[List[Tuple[int, int, float]]]:
    """`top_candidates`, with each row's cap spent on DISTINCT signature keys first.

    A row of 315 candidates whose 586-place population shares 136 distinct quantised keys
    is mostly copies: the same five slots five times over.  Spending the cap on the best
    candidate of each distinct key first, then filling the remainder in similarity order,
    buys diversity for free in compute -- and it can LOSE the truth, so the recall is
    measured, not assumed (`m19_dedup.json` reports the truth denominator before and after).

    `keys_b` is one key per node id in `nodes_b` (any hashable); a node with no key is
    treated as its own distinct key.  Flag OFF (the default) is exactly `top_candidates`.
    """
    import parameters as P
    if not bool(getattr(P, "PLACEMENT_CAP_DEDUP", False)) or keys_b is None:
        return top_candidates(matrix, nodes_b, base)
    key_of = {int(v): k for v, k in zip(nodes_b, keys_b)}
    out: List[List[Tuple[int, int, float]]] = []
    for i in range(len(matrix)):
        row = [(j, int(nodes_b[j]), float(matrix[i][j]))
               for j in range(len(nodes_b)) if float(matrix[i][j]) > 0.0]
        row.sort(key=lambda t: (-t[2], t[1]))
        seen: set = set()
        head: List[Tuple[int, int, float]] = []
        for t in row:
            k = key_of.get(t[1], ("__node__", t[1]))
            if k in seen:
                continue
            seen.add(k)
            head.append(t)
            if len(head) >= int(base):
                break
        chosen = {t[1] for t in head}
        rest = [t for t in row if t[1] not in chosen]
        out.append(head + rest[: max(0, int(base) - len(head))])
    return out


def top_candidates_adaptive(matrix: Sequence[Sequence[float]],
                            nodes_b: Sequence[int], base: int) -> List[List[Tuple[int, int, float]]]:
    """`top_candidates`, with each row's cap from `adaptive_cap` when the flag is on."""
    import parameters as P
    if not bool(getattr(P, "PLACEMENT_CAP_ADAPTIVE", False)):
        return top_candidates(matrix, nodes_b, base)
    out: List[List[Tuple[int, int, float]]] = []
    for i in range(len(matrix)):
        row = [(j, int(nodes_b[j]), float(matrix[i][j]))
               for j in range(len(nodes_b)) if float(matrix[i][j]) > 0.0]
        row.sort(key=lambda t: (-t[2], t[1]))
        cap = adaptive_cap(int(base), len(row))
        out.append(row[:cap])
    return out


def cand_cap() -> int:
    """The candidate cap: the frozen one unless `PLACEMENT_CAND_CAP` overrides it."""
    import parameters as P
    cap = int(getattr(P, "PLACEMENT_CAND_CAP", 0) or 0)
    return cap if cap > 0 else int(frozen()["cand_cap"])


def reset_cache() -> None:
    """Drop the loaded bundle.  A harness that switches table must call this."""
    global _BUNDLE, _FIT, _PFIT
    _BUNDLE = None
    _FIT = None
    _PFIT = None


def frozen() -> Dict[str, Any]:
    """The frozen bundle, loaded once and checked against the live constants."""
    global _BUNDLE, _FIT, _PFIT
    if _BUNDLE is None:
        from matching import placement_llr as L
        with open(active_path()) as fh:
            b = json.load(fh)
        _FIT, _PFIT, ae, ag = L.from_jsonbundle(b)   # raises on a cap mismatch
        b["_a_exist"], b["_a_geom"] = ae, ag
        _BUNDLE = b
    return _BUNDLE


def fit_objects():
    frozen()
    return _FIT, _PFIT


def override(bundle: Optional[Dict[str, Any]]) -> None:
    """FIT-ONLY: install a candidate bundle, or None to fall back to the file.

    The deployed path reads whatever `frozen()` returns, so a search over
    coefficients has to be able to present a candidate without touching the file
    on disk.  This is the seam: it validates the candidate exactly like the file
    (``from_jsonbundle`` refuses a bundle whose caps disagree with the live
    constants), it records that it is active in ``OVERRIDE`` so a caller can see
    it, and production never calls it -- nothing in the matcher, the alignment or
    the front end refers to it.
    """
    global _BUNDLE, _FIT, _PFIT, OVERRIDE
    if bundle is None:
        _BUNDLE = None
        _FIT = None
        _PFIT = None
        OVERRIDE = None
        return
    from matching import placement_llr as L
    b = dict(bundle)
    fit, pfit, ae, ag = L.from_jsonbundle(b)
    b["_a_exist"], b["_a_geom"] = float(ae), float(ag)
    _FIT, _PFIT = fit, pfit
    _BUNDLE = b
    OVERRIDE = {k: b[k] for k in ("beta", "cand_cap", "plus", "iteration") if k in b}


# ---------------------------------------------------------------------------
@dataclass
class Side:
    """One graph's placement payload, with the indices the scorer needs."""

    payload: Dict[Any, Any] = field(default_factory=dict)
    index: Dict[Tuple[int, int, str], Any] = field(default_factory=dict)
    incident: Dict[int, List[Tuple[int, bool, str]]] = field(default_factory=dict)
    lens: Dict[int, str] = field(default_factory=dict)
    nodes: Tuple[int, ...] = ()
    #: per-place data: the node positions the places were read at, and the local
    #: place spacing (nearest-neighbour distance among places).  Mission 9 step 5
    #: asks whether the tolerance should scale with this; it is carried here so
    #: the question can be asked without rebuilding anything.
    places: Tuple[Tuple[float, float], ...] = ()
    #: [M48 / Step 3] NODE -> THE POSITION ITS PLACE WAS READ AT.  `places` is the anchor list in
    #: node order and is NOT index-aligned with `nodes` (a subgraph carries nodes without anchors),
    #: which is why a pooled reading keyed off `zip(nodes, places)` silently lost a whole side.
    place_of_node: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    #: [M48 / Step 2b] THE POOLED READING, STORED WITH THE SIDE.  `pool` maps a node to its gated
    #: `PLACE_POOL` population and `pool_cover` to the figure-ground coverage the reading was taken
    #: with.  They are computed once, at BUILD time, and travel in the payload -- on disk under the
    #: same key -- so a stored view is scored without a live graph and the seed never repools a
    #: 1600-place side (measured: 14 s per side, 28 s per pair).
    pool: Dict[int, Any] = field(default_factory=dict)
    pool_cover: Dict[int, float] = field(default_factory=dict)
    spacing_median: float = float("nan")
    spacing_by_node: Dict[int, float] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return bool(self.payload) and bool(self.incident)


#: [MISSION 12 / step 1b] ONE SIDE PER IMAGE, NOT ONE PER PAIR-DIRECTION.
#: ``joint_mcs`` runs the alignment FORWARD and REVERSE, and each directional call
#: builds both sides -- so a gallery/query pair built the same image's payload up
#: to four times, and every build re-reads the edge payloads and the place
#: geometry off the same pixels.  ``build_side`` is a pure function of
#: ``(graph, image_u8, object_of, intra_only)`` plus the frozen parameter bundle,
#: so the result can be kept.
#:
#: The key is the IDENTITY of the graph object (held in the entry, so the id
#: cannot be recycled), a content hash of the pixels, and the switches that can
#: change the answer.  Anything else is a miss: a different graph object, a
#: different image, different switches or a different frozen bundle all rebuild.
#: A Side is a mutable dataclass, so the CACHE hands out the same object to every
#: caller -- callers must treat it as read-only, which every caller in the tree
#: does (the payload, its index and the incidence are built once and read).
_SIDE_CACHE: Dict[Tuple[Any, ...], Tuple[Any, "Side"]] = {}
_SIDE_CACHE_MAX = 96


def _image_digest(image_u8: Any) -> Any:
    """A content hash of the pixels (the graph cache's own key, when possible)."""
    try:
        from matching.placement_cache import key_for
        return key_for(image_u8)
    except Exception:
        try:
            import hashlib
            return hashlib.sha1(np.ascontiguousarray(image_u8).tobytes()).hexdigest()
        except Exception:
            return None


def _switch_digest() -> Any:
    """The frozen bundle (the only switch set that changes a payload)."""
    try:
        b = frozen()
        return tuple(sorted((str(k), repr(v)) for k, v in b.items()))
    except Exception:
        return None


#: Whether the payload is kept on disk.  THE DEFAULT LIVES HERE, NOT IN A PARAMETER READ: this file
#: is on the graph-build path, and `tests/test_m14_switch_digest` requires every parameter read on
#: that path to key the graph cache (`_FRONTEND_SWITCHES`).  A payload-cache switch does NOT change
#: the graph, so putting it in that digest would invalidate every cached graph for a switch that
#: cannot move one.  The caller that owns the switch (`joint_mcs.joint_mcs`) reads the parameter and
#: passes it; a caller that passes nothing gets the shipped answer.
_SIDE_DISK_DEFAULT = True


def build_side_cached(graph: Any, image_u8: Any, *,
                      object_of: Optional[Dict[int, int]] = None,
                      intra_only: bool = False,
                      disk: Optional[bool] = None) -> Side:
    """``build_side`` memoised per (graph object, pixels, switches), and ON DISK.

    [M45 / 2-3] THE PAYLOAD IS 80 % OF A COLD PAIR.  Measured on the pinned same-object pair: a pair
    costs ~25 s cold and ~3 s warm, and clearing this dict puts the 25 s back -- the side build, not
    the alignment, is what the read pays for every image it touches.  `build_side` is a pure function
    of (graph, pixels, switches), so the payload goes to `.cache/sidecache` under
    `placement_cache.key_for(image)` + the frozen bundle (`matching/placement_side_cache.py`): a read
    that follows a prebuild builds nothing, and a restarted worker rebuilds nothing either.

    The disk layer is behind `PLACEMENT_SIDE_DISK_CACHE`.  With it off this function is exactly the
    process memo it was, and no number anywhere can move: the disk entry IS the object this
    function would have returned, restored by pickle.
    """
    key = (id(graph), _image_digest(image_u8), id(object_of), bool(intra_only),
           _switch_digest())
    ent = _SIDE_CACHE.get(key)
    if ent is not None and ent[0] is graph:
        return ent[1]
    side = None
    if bool(_SIDE_DISK_DEFAULT if disk is None else disk):
        from matching import placement_side_cache as _SC
        side, _disk_hit = _SC.get_or_build(
            image_u8, _switch_digest(), object_of, bool(intra_only),
            lambda: build_side(graph, image_u8, object_of=object_of, intra_only=intra_only),
            # the GRAPH is part of the key: the payload is a function of the graph,
            # and the places-only/joined/full graphs over one image differ
            graph=graph)
    else:
        side = build_side(graph, image_u8, object_of=object_of, intra_only=intra_only)
    if len(_SIDE_CACHE) >= _SIDE_CACHE_MAX:
        _SIDE_CACHE.clear()
    _SIDE_CACHE[key] = (graph, side)
    return side


def build_side(graph: Any, image_u8: Any, *,
               object_of: Optional[Dict[int, int]] = None,
               intra_only: bool = False) -> Side:
    """Build one side's payload from an ImageGraph and the pixels it came from."""
    from matching import placement_edges as PE
    from matching.placement_scorer import incident_index, payload_index

    lens = PE.lens_map_of(graph)
    # [M15 / item 3] THE ENDPOINT LIST IS A SWITCH.  With PLACEMENT_M15_PLACES on the
    # list is the atlas place-lens list and `build_edges` selects it; passing an
    # explicit list here would silently override the flag (an explicit argument wins
    # by design), so the frozen list is passed only when the flag is off.
    import parameters as _P
    _ends = (None if bool(getattr(_P, "PLACEMENT_M15_PLACES", False))
             else tuple(frozen()["endpoint_lenses"]))
    pay = PE.build_edges(graph.subgraph, image_u8, object_of=object_of,
                         intra_only=intra_only, lens_map=lens,
                         endpoint_lenses=_ends)
    sub = graph.subgraph
    pos = {int(n): (float(sub.anchor_of_node[n][0]),
                    float(sub.anchor_of_node[n][1]))
           for n in sorted(sub.nodes) if n in sub.anchor_of_node}
    places = tuple(pos[n] for n in sorted(pos))
    spacing_med = float("nan")
    spacing_by_node: Dict[int, float] = {}
    if len(places) >= 2:
        arr = np.asarray(places, dtype=float)
        d = np.hypot(arr[:, None, 0] - arr[None, :, 0],
                     arr[:, None, 1] - arr[None, :, 1])
        np.fill_diagonal(d, np.inf)
        spacing_med = float(np.median(np.min(d, axis=1)))
        for k, n in enumerate(sorted(pos)):
            spacing_by_node[int(n)] = float(np.min(d[k]))
    side = Side(payload=pay, index=payload_index(pay),
                incident=incident_index(pay), lens=lens,
                nodes=tuple(sorted(int(n) for n in sub.nodes)),
                places=places, place_of_node=dict(pos), spacing_median=spacing_med,
                spacing_by_node=spacing_by_node)
    if (bool(getattr(_P, "PLACEMENT_POOL_SEED", False))
            or bool(getattr(_P, "PLACEMENT_PLACE_SIG", False))):
        #: [M48 / Step 2b, M52 / Step 2] built ONCE, stored in the payload (and on disk with it).
        #: A view scored from a stored side needs no graph and no repooling.
        from matching import placement_pool as _PP

        side.pool, side.pool_cover = _PP.side_pool(side, image_u8, graph=graph)
    return side


# ---------------------------------------------------------------------------
def top_candidates(matrix: Sequence[Sequence[float]],
                   nodes_b: Sequence[int], cap: int
                   ) -> List[List[Tuple[int, int, float]]]:
    """Per row: the ``cap`` best candidates as ``(column, node id, similarity)``.

    The COLUMN indexes the matrix; the NODE ID is what the payload and the
    context speak.  Keeping both is what stops a position being read as an id --
    the first version of this module did exactly that and scored 0.002 agreement
    with the harness while looking plausible.  Deterministic: ties break on the
    node id, as the harness sorts.
    """
    out: List[List[Tuple[int, int, float]]] = []
    for i in range(len(matrix)):
        row = [(j, int(nodes_b[j]), float(matrix[i][j]))
               for j in range(len(nodes_b)) if float(matrix[i][j]) > 0.0]
        row.sort(key=lambda t: (-t[2], t[1]))
        out.append(row[:int(cap)])
    return out


def enun_rows(matrix, nodes_b, rows):
    """(row index, cells to score): every positive cell of the row.

    ``rows`` (the capped candidate list) fixes the CONTEXT; the cells returned
    here are what gets re-scored.  See rescore_matrix for why the two differ.
    """
    for i in range(len(matrix)):
        cells = [(j, int(nodes_b[j]), float(matrix[i][j]))
                 for j in range(len(nodes_b)) if float(matrix[i][j]) > 0.0]
        yield i, cells


def _pair_normalised() -> bool:
    """Is the placement term the mean over judged pairs?

    Two dark flags ask for the same shape: ``PLACEMENT_PAIR_NORMALISED`` (M10 step
    4b) and ``PLACEMENT_E_NORMALISED`` (M12 step 2, the FIT-chosen reading of E,
    which also carries the minimum-judged refusal).  With both off this returns
    False and every caller uses the sum-over-the-cap arithmetic it had before
    either flag existed.
    """
    try:
        import parameters as P
        return bool(getattr(P, "PLACEMENT_PAIR_NORMALISED", False)
                    or getattr(P, "PLACEMENT_E_NORMALISED", False))
    except Exception:
        return False


def _min_judged() -> int:
    """The minimum judged-slot count a pair needs to be read (DARK, M12 step 2)."""
    try:
        import parameters as P
        return int(getattr(P, "PLACEMENT_E_MIN_JUDGED", 0) or 0)
    except Exception:
        return 0


def _spacing_tol_fn(side_a: "Side", side_b: "Side"):
    """A per-pair tolerance function, or None when the spacing rule is dark.

    Mission 10 step 4a: the frozen tolerance was fitted where places sit ~6 px
    apart; on a denser image an absolute tolerance covers a different fraction of
    a place spacing.  When PLACEMENT_SPACING_TOL is on, the tolerance for a pair is
    scaled from the local spacing of the two places (maximum of the two, so the
    coarser place decides), using numbers fitted on synthetic FIT only.
    """
    try:
        from matching import placement_spacing as SP
        if not SP.enabled("tol"):
            return None
    except Exception:
        return None
    from matching import placement_llr as L

    def tol_of(u: int, v: int) -> float:
        return SP.tol_for(side_a.spacing_by_node.get(int(u)),
                          side_b.spacing_by_node.get(int(v)),
                          L.FIXED_TOL, fallback=side_a.spacing_median)
    return tol_of


def context_mapping(rows: Sequence[Sequence[Tuple[int, int, float]]],
                    nodes_a: Sequence[int],
                    side_a: Side, side_b: Side, *,
                    use_geometry: bool = True,
                    iters: Optional[int] = None,
                    margin: Optional[float] = None,
                    mutual: Optional[bool] = None,
                    max_rivals: Optional[int] = None,
                    rival_tol: Optional[float] = None,
                    stats: Optional[Dict[str, Any]] = None
                    ) -> Dict[int, int]:
    """N's mapping, then the damped context iteration over the same rows."""
    from matching import placement_context as Ctx
    from matching import placement_llr as L

    b = frozen()
    fit, pfit = fit_objects()
    a_e = float(b["_a_exist"])
    a_g = float(b["_a_geom"]) if use_geometry else 0.0
    it = int(b["iteration"]["iters"] if iters is None else iters)
    mar = float(b["iteration"]["margin"] if margin is None else margin)
    mut = bool(b["iteration"]["mutual"] if mutual is None else mutual)
    # [M17 / O2] the place-regime constants, when the re-fit flag is on.  They are read
    # here rather than baked into `placement_context` so the frozen tiling constants stay
    # exactly what they were for every existing caller.
    import parameters as _P
    if bool(getattr(_P, "PLACEMENT_CONTEXT_M17", False)):
        it = int(getattr(_P, "PLACEMENT_CONTEXT_M17_ITERS", it))
        mar = float(getattr(_P, "PLACEMENT_CONTEXT_M17_MARGIN", mar))
        mut = bool(getattr(_P, "PLACEMENT_CONTEXT_M17_MUTUAL", mut))
        if max_rivals is None:
            max_rivals = int(getattr(_P, "PLACEMENT_CONTEXT_M17_MAX_RIVALS", 1))
        if rival_tol is None:
            rival_tol = float(getattr(_P, "PLACEMENT_CONTEXT_M17_RIVAL_TOL", 0.02))
    beta = float(b["beta"])

    cands: Dict[int, List[Tuple[int, float]]] = {}
    sim: Dict[Tuple[int, int], float] = {}
    base: Dict[int, int] = {}
    for i, row in enumerate(rows):
        u = int(nodes_a[i])
        if not row:
            continue
        cands[u] = [(int(vid), float(sim_v)) for (_j, vid, sim_v) in row]
        for (_j, vid, sim_v) in row:
            sim[(u, int(vid))] = float(sim_v)
        base[u] = int(row[0][1])

    # [M17 / O2] THE ASSIGNMENT START.  It replaces the per-node argmax the damped
    # iteration starts from -- nothing else changes, and with the flag off this block
    # does not run at all.  Two mechanisms: a bijection (two places cannot claim the
    # same reference place) and a rotation-invariant configuration term, so the start
    # is not computed from the mapping it is supposed to fix.
    if bool(getattr(_P, "PLACEMENT_CONTEXT_CONSENSUS", False)) and cands:
        # [M18 / O2] the rotation-consensus start.  It SUPERSEDES the plain assignment
        # (it restricts that bijection to the shift-consistent pairs), so it is checked
        # first and the assignment flag becomes a fallback for when it has no votes.
        from matching import placement_context as _Ctx3
        _cs: Dict[str, Any] = {}
        _con = _Ctx3.consensus_mapping(
            sorted(cands), cands, side_a, side_b,
            lam=float(getattr(_P, "PLACEMENT_CONTEXT_CONSENSUS_LAMBDA", 0.5)),
            tol=float(getattr(_P, "PLACEMENT_CONTEXT_CONSENSUS_TOL", 0.175)),
            n_modes=int(getattr(_P, "PLACEMENT_CONTEXT_CONSENSUS_MODES", 1)),
            soft=bool(getattr(_P, "PLACEMENT_CONTEXT_CONSENSUS_SOFT", False)),
            bonus=float(getattr(_P, "PLACEMENT_CONTEXT_CONSENSUS_BONUS", 0.15)),
            stats=_cs)
        if _con:
            for _u, _v in _con.items():
                base[_u] = _v
        if stats is not None:
            stats.update({"consensus": _cs.get("consensus"),
                          "consensus_fallback": _cs.get("consensus_fallback")})
    if (bool(getattr(_P, "PLACEMENT_CONTEXT_ASSIGN", False)) and cands
            and not bool(getattr(_P, "PLACEMENT_CONTEXT_CONSENSUS", False))):
        from matching import placement_context as _Ctx2
        _asg = _Ctx2.assignment_mapping(
            sorted(cands), cands, side_a, side_b,
            lam=float(getattr(_P, "PLACEMENT_CONTEXT_ASSIGN_LAMBDA", 0.5)))
        for _u, _v in _asg.items():
            base[_u] = _v
        if stats is not None:
            stats.update({"assign": True, "assign_n": len(_asg)})

    tol_of = _spacing_tol_fn(side_a, side_b)
    norm = _pair_normalised()

    def score(u: int, v: int, m: Mapping[int, int]) -> float:
        term = L.plus_score(u, int(v), m, side_a.incident, side_a.index,
                            side_b.index, fit, pfit, float(a_e), float(a_g),
                            tol=(None if tol_of is None else tol_of(u, v)),
                            normalise=norm, min_judged=_min_judged())
        return (1.0 - beta) * sim.get((int(u), int(v)), 0.0) + beta * term

    if max_rivals is None:
        max_rivals = int(b["iteration"].get("max_rivals", 1))
    if rival_tol is None:
        rival_tol = float(b["iteration"].get("rival_tol", 0.02))
    return Ctx.iterate_context(sorted(cands), cands, base, score, iters=it,
                               margin=mar, mutual=mut, max_rivals=int(max_rivals),
                               rival_tol=float(rival_tol), stats=stats)


def _colour_weight_pair(w: Optional[float] = None,
                        w_cfg: Optional[float] = None) -> Tuple[float, float]:
    """[M43 / 1b] THE COLOUR BLEND WEIGHTS, read in one place for both storage forms.

    `apply_node_colour` (dense) and `rescore_rows` (candidates) must refuse the same
    configurations, or the two storage forms could disagree on a corpus of one.  The rule is the
    M31 composition fix, unchanged: `w_cfg` is the weight of a term that is actually IN the matrix.
    """
    import parameters as P
    ww = float(getattr(P, "PLACEMENT_NODE_COLOUR_W", 0.10) if w is None else w)
    desc_on = bool(getattr(P, "PLACEMENT_NODE_DESC", False))
    wc = float((getattr(P, "PLACEMENT_NODE_DESC_W", 0.25) if w_cfg is None else w_cfg)
               if desc_on else 0.0)
    if ww + wc > 1.0:
        FAILURES["colour_weight_refused"] = FAILURES.get("colour_weight_refused", 0) + 1
        raise ValueError("PLACEMENT_NODE_COLOUR_W %r + descriptor weight %r exceeds 1.0"
                         % (ww, wc))
    return ww, wc


def rescore_rows(rows: List[Dict[int, float]],
                 nodes_a: Sequence[int], nodes_b: Sequence[int],
                 side_a: Side, side_b: Side, *,
                 use_geometry: bool = True,
                 stats: Optional[Dict[str, Any]] = None,
                 images: Optional[Sequence[Any]] = None
                 ) -> List[Dict[int, float]]:
    """[M43 / 1b] `rescore_matrix` ON CANDIDATE ROWS: one `{column: similarity}` per node.

    Same stages, same order, same arithmetic as the dense version -- the configuration descriptor,
    the colour term, the candidate cap, the context, and the re-scoring of every positive cell.  It
    is possible to write it once because every stage of `rescore_matrix` SKIPS a cell of value 0
    (`> 0.0` in `apply_node_descriptor`, in `apply_node_colour`, in `top_candidates`, in
    `enun_rows`), so the candidates are the whole population it ever reads.  `rescore_matrix` is now
    a wrapper that builds these rows out of the rectangle and expands the result, which is what
    makes the two storage forms identical BY CONSTRUCTION rather than by luck.
    """
    from matching import placement_llr as L

    b = frozen()
    fit, pfit = fit_objects()
    a_e = float(b["_a_exist"])
    a_g = float(b["_a_geom"]) if use_geometry else 0.0
    beta = float(b["beta"])
    cap = cand_cap()
    import parameters as P

    # ---- 1. the configuration descriptor, per cell, with the row's own band.
    if bool(getattr(P, "PLACEMENT_NODE_DESC", False)):
        from matching import placement_context as Ctx
        kk = int(getattr(P, "PLACEMENT_NODE_DESC_K", 24))
        ww = min(max(float(getattr(P, "PLACEMENT_NODE_DESC_W", 0.5)), 0.0), 1.0)
        mc = int(getattr(P, "PLACEMENT_NODE_DESC_MAXCELLS", 96))
        desc_q = {int(u): Ctx.config_descriptor(side_a, int(u)) for u in nodes_a}
        desc_r = {int(v): Ctx.config_descriptor(side_b, int(v)) for v in nodes_b}
        for i, u in enumerate(nodes_a):
            row = rows[i]
            live = [(j, float(v)) for j, v in row.items() if float(v) > 0.0]
            if not live:
                continue
            live.sort(key=lambda t: (-t[1], int(nodes_b[t[0]])))
            s_k = live[min(kk, len(live)) - 1][1]
            thr = (1.0 - ww) * s_k
            band = [(j, s) for (j, s) in live if s >= thr] if mc > 0 else list(live)
            if mc > 0 and len(band) > mc:
                FAILURES["desc_capped"] = FAILURES.get("desc_capped", 0) + 1
                band = band[:mc]
            dq = desc_q.get(int(u))
            for (j, s) in band:
                c = Ctx.config_similarity(dq, desc_r.get(int(nodes_b[j])))
                row[j] = (1.0 - ww) * s + ww * c

    # ---- 2. the colour term, per cell.
    if (images is not None and len(images) == 2
            and bool(getattr(P, "PLACEMENT_NODE_COLOUR", False))):
        ww_col = float(getattr(P, "PLACEMENT_NODE_COLOUR_W", 0.10))
        if ww_col > 0.0:
            _colour_weight_pair()          # the same refusal as the dense path
            fa = _node_colour(images[0], nodes_a, side_a)
            fb = _node_colour(images[1], nodes_b, side_b)
            used = 0
            for i, u in enumerate(nodes_a):
                ca = fa.get(int(u))
                if ca is None:
                    continue
                row = rows[i]
                for j, val in list(row.items()):
                    cb = fb.get(int(nodes_b[j]))
                    if cb is None or float(val) <= 0.0:
                        continue
                    cos = _colour_sim(ca, cb)
                    row[j] = (1.0 - ww_col) * float(val) + ww_col * cos
                    used += 1
            FAILURES["colour_cells"] = FAILURES.get("colour_cells", 0) + used

    # ---- 2b. [M48 / SEED] the pooled signature may CREATE a candidate the kernel could not see.
    # Every stage below skips a cell of value 0, so the kernel's zeros are a mask the matcher can
    # never look past.  With the flag on, a zero cell whose places agree in their gated pooled
    # reading is opened at a small positive value (`matching/placement_pool.py`), and it then runs
    # through the cap, the context and the LLR blend exactly like any other cell.
    if bool(getattr(P, "PLACEMENT_POOL_SEED", False)):
        from matching import placement_pool

        n_new = placement_pool.seed_cells(rows, nodes_a, nodes_b, side_a, side_b, images,
                                          stats=stats)
        FAILURES["pool_seed_cells"] = FAILURES.get("pool_seed_cells", 0) + int(n_new)

    if stats is not None:
        from matching.m15_manifest import effective_flags
        stats["effective"] = effective_flags()
        stats["effective"]["llr_table"] = os.path.basename(active_path())
        stats["effective"]["cand_cap_resolved"] = int(cap)

    # ---- 3. the candidate cap: the population the context chooses between.
    rows_top: List[List[Tuple[int, int, float]]] = []
    for i in range(len(rows)):
        row = [(j, int(nodes_b[j]), float(v)) for j, v in rows[i].items() if float(v) > 0.0]
        row.sort(key=lambda t: (-t[2], t[1]))
        rows_top.append(row[:int(cap)])

    # ---- 4. the context, from that capped population only.
    ctx = context_mapping(rows_top, nodes_a, side_a, side_b,
                          use_geometry=use_geometry, stats=stats)

    # ---- 5. the blend, on EVERY positive cell of the row (see rescore_matrix).
    tol_of = _spacing_tol_fn(side_a, side_b)
    norm = _pair_normalised()
    scored = 0
    changed = 0
    for i, u in enumerate(nodes_a):
        row = rows[i]
        for j, s in row.items():
            scored += 1
            vid = int(nodes_b[j])
            term = L.plus_score(int(u), vid, ctx, side_a.incident, side_a.index,
                                side_b.index, fit, pfit, a_e, a_g,
                                tol=(None if tol_of is None else tol_of(int(u), vid)),
                                normalise=norm, min_judged=_min_judged())
            new_val = (1.0 - beta) * float(s) + beta * float(term)
            if abs(new_val - float(s)) > 1e-12:
                changed += 1
            row[j] = new_val
    if stats is not None:
        stats["cells_changed"] = changed
        stats["cells_scored"] = int(scored)
        stats["rows"] = len(rows_top)
        stats["context_agreement_with_n"] = _agree(
            ctx, {int(nodes_a[i]): int(r[0][1]) for i, r in enumerate(rows_top) if r})
    return rows


def rescore_matrix(matrix: Sequence[Sequence[float]],
                   nodes_a: Sequence[int], nodes_b: Sequence[int],
                   side_a: Side, side_b: Side, *,
                   use_geometry: bool = True,
                   stats: Optional[Dict[str, Any]] = None,
                   images: Optional[Sequence[Any]] = None
                   ) -> List[List[float]]:
    """The candidate-level re-scoring the mission asks the matcher to apply.

    [M43 / 1b] This is now the DENSE STORAGE FORM of `rescore_rows`: it hands the positive cells
    over as candidate rows, gets them back re-scored, and writes them into the copy of the matrix.
    Every stage it used to run itself skipped zeros, so the values are the ones this function always
    produced, and the sparse path produces the same ones (pinned by a test).
    """
    rows = [{j: float(matrix[i][j]) for j in range(len(nodes_b))
             if float(matrix[i][j]) > 0.0}
            for i in range(len(matrix))]
    rows = rescore_rows(rows, nodes_a, nodes_b, side_a, side_b,
                        use_geometry=use_geometry, stats=stats, images=images)
    out: List[List[float]] = [[float(x) for x in r] for r in matrix]
    for i, row in enumerate(rows):
        for j, v in row.items():
            out[i][j] = v
    return out


def argmax_mapping(rows: Sequence[Sequence[Tuple[int, int, float]]],
                   nodes_a: Sequence[int], nodes_b: Sequence[int],
                   side_a: Side, side_b: Side, *,
                   use_geometry: bool = True) -> Dict[int, int]:
    """EQUIVALENCE MODE: the harness's own decision rule, per node.

    Take the scored row, argmax, done.  Returns NODE IDS.  This exists so the
    deployed path can be shown to make the SAME choice as the harness on the same
    candidates; any difference is a wiring bug, not a modelling choice.
    """
    from matching import placement_llr as L

    b = frozen()
    fit, pfit = fit_objects()
    a_e = float(b["_a_exist"])
    a_g = float(b["_a_geom"]) if use_geometry else 0.0
    beta = float(b["beta"])
    ctx = context_mapping(rows, nodes_a, side_a, side_b,
                          use_geometry=use_geometry)
    norm = _pair_normalised()
    out: Dict[int, int] = {}
    for i, row in enumerate(rows):
        if not row:
            continue
        u = int(nodes_a[i])
        best_vid, best_val = -1, -float("inf")
        for (_j, vid, s) in row:
            term = L.plus_score(u, int(vid), ctx, side_a.incident, side_a.index,
                                side_b.index, fit, pfit, a_e, a_g,
                                normalise=norm, min_judged=_min_judged())
            val = (1.0 - beta) * float(s) + beta * float(term)
            if val > best_val:
                best_val, best_vid = val, int(vid)
        out[u] = best_vid
    return out


def _agree(a: Mapping[int, int], b: Mapping[int, int]) -> float:
    keys = [k for k in a if k in b]
    if not keys:
        return float("nan")
    return float(sum(1 for k in keys if a[k] == b[k]) / len(keys))
