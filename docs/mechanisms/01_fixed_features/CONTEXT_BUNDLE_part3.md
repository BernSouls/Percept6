            # KEY. The population carries the signed value, so two
            # polarities that fall in the same class but at different
            # strengths are no longer identical.
            pop = population_from_values("POLARITY", (signed_polarity,))
            sigma = TypedSignature(
                kind="CANONICAL",
                class_="POLARITY",
                relation="LUMINANCE_POLARITY",
                quantized=_pol_slots,
                population=pop,
            )
            emitted.append(Detection(
                k="Polarity",
                source_layer=1,
                scale=0,
                sigma=sigma,
                alpha=anchor,
                z=1.0,
                t=t,
                rho=(("entity", anchor, 0, "+"),)))

        self._emitted_total += len(emitted)
        return emitted

    @staticmethod
    def _field_quadrature_at(simple, anchor_positions, anchor):
        """[M57 / 3.9] The field's even channel at the anchor's SUB-PIXEL position, ON/OFF split.

        `simple` is (n_theta, n_sf, n_phase, H, W) with phase 0 the EVEN (cosine) channel.
        The value returned per channel is the bilinear sample at the anchor's exact (x, y) --
        not the nearest pixel: an anchor whose position is 10.6 is read at 10.6, so a node that
        slides across a pixel boundary does not change its polarity.

        The ON and OFF halves are the positive and negative parts of that sample, summed over
        (theta, sf): `{"simple": even, "on": ..., "off": ...}`.  `_anchor_polarity` uses the
        split when it is present and falls back to the signed mean when it is not, so a caller
        that hands it a bare `simple` array (the older entry shape) still works.
        """
        if simple is None:
            return None
        pos = (anchor_positions or {}).get(anchor)
        if pos is None or len(pos) < 2:
            return None
        try:
            arr = simple if getattr(simple, "ndim", 0) == 5 else np.asarray(simple)
            if arr.ndim != 5 or arr.shape[2] < 1:
                return None
            h, w = arr.shape[-2], arr.shape[-1]
            fx, fy = float(pos[0]), float(pos[1])
            if not (np.isfinite(fx) and np.isfinite(fy)):
                return None
            x0 = int(math.floor(fx))
            y0 = int(math.floor(fy))
            if not (0 <= x0 < w and 0 <= y0 < h):
                return None
            x1 = min(w - 1, x0 + 1)
            y1 = min(h - 1, y0 + 1)
            ax = fx - x0
            ay = fy - y0
            # [A6/FF-13] slice the 4 neighbour pixels BEFORE the
            # float64 cast -- casting the whole (n_theta, n_sf, H, W)
            # even plane per anchor allocated tens of MB for 4 pixels
            # of actual use.  float32->float64 conversion is exact,
            # so the bilinear result is bit-identical.
            _ev = arr[:, :, 0]
            v = (np.asarray(_ev[:, :, y0, x0], dtype=np.float64) * (1.0 - ax) * (1.0 - ay)
                 + np.asarray(_ev[:, :, y0, x1], dtype=np.float64) * ax * (1.0 - ay)
                 + np.asarray(_ev[:, :, y1, x0], dtype=np.float64) * (1.0 - ax) * ay
                 + np.asarray(_ev[:, :, y1, x1], dtype=np.float64) * ax * ay)
            on = float(np.maximum(v, 0.0).sum())
            off = float(np.maximum(-v, 0.0).sum())
            return {"simple": v.reshape(1, v.size, 1), "on": on, "off": off,
                    "polarity_split": ((on - off) / (on + off)) if (on + off) > 1e-12 else 0.0}
        except Exception:
            return None

    @staticmethod
    def _anchor_polarity(g):
        """[TIER-1 Fix A] The polarity of an anchor: the 3-class LOOKUP KEY
        plus the SIGNED continuous value behind it.

        Returns (class, signed): class 0 = OFF-dominant, 1 = balanced,
        2 = ON-dominant; signed is the magnitude-weighted mean of the even
        Gabor channel over its rms, in [-1, 1]. The class is the index; the
        signed value is the MEASUREMENT, and it is what the population code
        carries -- two polarities in the same class but of different
        strength are no longer identical.
        """
        simple = g.get("simple")
        if simple is None or simple.size == 0:
            return 1, 0.0
        # [V9.3 CORRECTION] The array is (n_theta, n_sf, n_phase) with
        # n_phase == 2 (phases 0 and pi/2), NOT (n_theta, n_sf, 2) as
        # the original fix text claimed. Both happen to index the same
        # way -- `simple[:, :, 0]` is the even (cosine) channel -- but
        # the shape claim was wrong and would mislead anyone writing a
        # guard. See B.6 (`r["gabor_simple"] = simple[:, :, :, cy, cx]`
        # over a 5-D `simple`) and B.3 (`phases = (0.0, pi/2)`).
        even = np.asarray(simple[:, :, 0], dtype=np.float32).ravel()
        weights = np.abs(even)
        total_w = float(weights.sum())
        if total_w < 1e-9:
            return 1, 0.0
        mean_signed = float((even * weights).sum() / total_w)
        rms = float(np.sqrt((even ** 2).mean())) + 1e-9
        normalized = mean_signed / rms
        # [M57 / 3.9] WHEN THE CALLER HANDS BOTH HALVES, THE SIGNED VALUE IS THE SPLIT.
        # `_field_quadrature_at` separates the ON and OFF evidence before combining it:
        #   (ON - OFF) / (ON + OFF),
        # which is the quantity the `POLARITY` slot declares (0 OFF-dominant, 1 balanced,
        # 2 ON-dominant).  The mean-over-rms above stays as the fallback for a caller that
        # hands a bare `simple` array, and the two agree in sign by construction (the split is
        # the same sum with its two halves kept apart).
        _split = g.get("polarity_split") if isinstance(g, dict) else None
        if _split is not None:
            # [Audit-2] a bool or non-finite split is NO measurement,
            # never a verdict: min/max clamping would silently turn
            # NaN into -1.0 (strong OFF-dominant) and +inf into +1.0.
            if isinstance(_split, bool):
                return 1, 0.0
            try:
                _split_f = float(_split)
            except (TypeError, ValueError):
                return 1, 0.0
            if not math.isfinite(_split_f):
                return 1, 0.0
            normalized = _split_f
        # [Audit-2] the fallback ratio can also be non-finite (a NaN/inf
        # sample in `simple`): abstain-balanced, never a clamped verdict.
        if not math.isfinite(normalized):
            return 1, 0.0
        # [Audit] the POLARITY axis is declared [-1, 1]: the
        # |even|-weighted mean over the unweighted rms can exceed it
        # on spiky arrays (one dominant sample), and a hand-built
        # polarity_split need not be in range either -- clamp both
        # branches onto the declared span before classifying.
        normalized = min(1.0, max(-1.0, float(normalized)))
        if normalized > P.POLARITY_ON_THRESHOLD:
            return 2, float(normalized)
        if normalized < -P.POLARITY_ON_THRESHOLD:
            return 0, float(normalized)
        return 1, float(normalized)



def compute_polarity_bin(observation, u):
    """[Option (b) directive] Polarity class for one anchor, or None.

    The classification itself is `PolarityLens._anchor_polarity` -- this
    wrapper exists so a second lens reuses it verbatim (one implementation,
    two entry shapes: per-anchor accessor here; the lens's own
    per-detection path there). Returns None when the anchor carries no
    Gabor response, which is the "not derivable -> skip" case: callers
    must NOT default to balanced (1).
    """
    getter = getattr(observation, "get_gabor_responses", None)
    if getter is None:
        return None
    g = getter(u)
    if g is None:
        return None
    return PolarityLens._anchor_polarity(g)

```

### `fixed_features/build.py:1-526`

```python
"""Build one view graph without loading the episode or matching pipeline.

Build G: ``orchestration/binder.py`` is deleted.  The binder used to mint
pattern nodes AND emit ~500k candidate typed edges per view (~98% discarded);
``matching/m70/`` never consumed those edges -- it reads only

* ``subgraph.anchor_of_node`` (anchor positions of place-lens nodes),
* ``node_positions`` (the read-only side-car for higher-tier nodes), and
* ``sigs`` (landmark family + corner/junction/termination/border-ownership
  flags, via the signature provider).

This builder therefore keeps the binder's NODE-MINTING choreography exactly
(same detections, same order, same dedupe, same position gate -- so node ids,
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
    from contracts.graph_types import Subgraph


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
    #: (including higher-tier detections that have no `anchor_of_node` entry).
    #: Read-only side-car: never mutates `subgraph.anchor_of_node`.
    node_positions: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    #: per-lens detection counts: raw V1, after surround suppression, higher
    det_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    #: the lenses of the higher tier that were skipped (empty declared input)
    skipped_lenses: List[str] = field(default_factory=list)
    #: number of T-junction sites the observation handed to the writer
    n_t_junctions: int = 0
    #: [Build C1] read-only observation geometry side-cars: T-junction contact
    #: points ``(x, y, confidence)`` and 3D-vertex / corner junctions
    #: ``(subtype, x, y, confidence)`` with subtype in {"Y","L","ARROW"}.
    t_junction_positions: List[Tuple[float, float, float]] = field(default_factory=list)
    vertex_junction_positions: List[Tuple[str, float, float, float]] = field(default_factory=list)
    n_vertex_junctions: int = 0
    #: (lens, anchor, z, Detection.scale) of every V1 detection kept after
    #: surround suppression -- the two Detection fields the old CO_LOCATED
    #: writer read (kept as a measurement side-car).
    v1_dets: List[Tuple[str, Any, float, Any]] = field(default_factory=list)
    seconds: float = 0.0


def _t_junction_sidecar(records: Sequence[Any]) -> List[Tuple[float, float, float]]:
    """Finite ``(x, y, confidence)`` contact points from observation T records."""
    out: List[Tuple[float, float, float]] = []
    for rec in records or ():
        try:
            if isinstance(rec, (tuple, list)) and len(rec) >= 3:
                pt = rec[2]
                conf = float(rec[3]) if len(rec) > 3 else 1.0
            else:
                continue
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(conf):
            out.append((x, y, conf))
    out.sort(key=lambda r: (round(r[1], 6), round(r[0], 6), -round(r[2], 9)))
    return out


def _vertex_junction_sidecar(records: Sequence[Any]
                             ) -> List[Tuple[str, float, float, float]]:
    """Finite ``(subtype, x, y, confidence)`` records from the observation."""
    out: List[Tuple[str, float, float, float]] = []
    for rec in records or ():
        try:
            if isinstance(rec, (tuple, list)) and len(rec) >= 3:
                subtype = str(rec[0]).upper()
                pt = rec[1]
                conf = float(rec[2])
            else:
                continue
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError, IndexError):
            continue
        if subtype not in ("Y", "L", "ARROW"):
            continue
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(conf):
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
        from contracts.place_key import is_place_lens, place_layer_on
        k = str(getattr(det, "k", "") or "")
        if k and not (place_layer_on() and is_place_lens(k)):
            return
        p = positions.get(getattr(det, "alpha", None))
    if p is not None:
        cg.note_pattern_node_position(nid, p)


def build_graph(image: np.ndarray, name: str = "",
                record_co_located: bool = True, *,
                n_steps: int = 1,
                trace: Optional[Dict[str, Any]] = None) -> ImageGraph:
    """Observe, settle, suppress, mint pattern nodes, and read one view.

    ``n_steps`` [STAGE 6 / 0a] THE MULTI-STEP ROUTE.  With ``n_steps = N > 1``
    the SAME image is presented N times (t = 0 .. N-1) to ONE ConceptGraph /
    SettleLoop; between presentations the writer closes the step with
    ``ConceptGraph.step_28_update_edges`` (a no-op now that no edges are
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
    import contracts._text as P
    from contracts.concept_graph import ConceptGraph
    from contracts.hashing import _detection_sort_key
    from contracts.place_key import sig_hash_of
    from fixed_features.settle import SettleLoop
    from fixed_features.higher import HigherLensTier, _HIGHER_LENS_OUTPUT_SORTED
    from fixed_features.observation import derive_anchor_positions, derive_extraction_scale, make_signature_provider, observed_subgraph, surround_suppress
    from fixed_features.derived_common import LENS_DECLARATION_BY_NAME, declared_lens_order, junction_alias, missing_inputs_runs_empty
    from fixed_features.observation_2d import Observation2D

    t_start = time.time()
    n_steps = max(1, int(n_steps))
    t = 0
    cg = ConceptGraph()
    host = HigherLensTier(cg)

    t_junction_positions: List[Tuple[float, float, float]] = []
    vertex_junction_positions: List[Tuple[str, float, float, float]] = []

    # --- node minting (the binder's registration half, without its edges) ---
    # Per-step pattern-presence sets, mirroring the binder's lifecycle:
    #   * V1 patterns are minted for EVERY V1 detection (population folding
    #     per detection, as the binder's dict comprehension did);
    #   * higher-tier patterns are minted once per (lens, hash) per step and
    #     skipped when the pattern is already present as V1 or higher.
    v1_present: set = set()
    higher_present: set = set()
    v1_node_ids: Dict[Any, int] = {}
    higher_node_ids: Dict[Any, int] = {}

    def _mint_v1(dets_sorted, positions) -> Dict[Any, int]:
        node_ids: Dict[Any, int] = {}
        for d in dets_sorted:
            node_ids[d] = cg.get_or_create_pattern_node(
                d.k, sig_hash_of(d), signature=d.sigma)
        for d, nid in node_ids.items():
            cg.note_pattern_node_anchor(nid, d.alpha)
        # Delayed position pass (the binder assigned its step map only after
        # minting V1 nodes; capturing inline would read the previous step).
        for d, nid in node_ids.items():
            _remember_position(cg, nid, d, positions)
        return node_ids

    def _mint_higher(dets, positions) -> None:
        for d in tuple(sorted(set(dets), key=_detection_sort_key)):
            pat = (d.k, sig_hash_of(d))
            if pat in higher_present or pat in v1_present:
                continue
            nid = cg.get_or_create_pattern_node(d.k, pat[1], signature=d.sigma)
            higher_node_ids[d] = nid
            cg.note_pattern_node_anchor(nid, d.alpha)
            _remember_position(cg, nid, d, positions)
            higher_present.add(pat)

    try:
        # 1. observation (the same image at every presentation)
        obs = Observation2D.from_image(image, rich=False)
        # one settle loop for the whole run, as Pipeline keeps one
        loop = SettleLoop()
        for t in range(n_steps):
            if t > 0:
                # Close the previous presentation (weight EMA over edges;
                # no edges are written any more, so this is a no-op walk).
                cg.step_28_update_edges(t - 1)
            v1_present = set()
            higher_present = set()
            v1_node_ids = {}
            higher_node_ids = {}
            # 2. V1 lens tier through the settle route (Pipeline.step,
            #    "Step 2", raw-image branch; Pipeline._settle_loop_step).
            #    `_ap` is the caller-owned map the GABOR runner writes its
            #    tuple anchors into.
            _ap = derive_anchor_positions(obs)
            # [R2/A6 fix] snapshot BEFORE loop.step: step writes lens
            # anchors (Peak/Chain/Corner/EndStopped) into _ap, and
            # aliasing anchor_positions to _ap leaked them into the
            # region-only map (returned in trace, read by the illusory
            # inducer lookup).  derive is pure in obs, so the snapshot
            # equals the pre-A6 fresh derive without recomputing
            # gabor_place_positions.
            anchor_positions = dict(_ap)
            D_raw = loop.step(t, obs, anchor_positions=_ap)
            _lens_positions = _ap

            binder_positions = dict(anchor_positions)
            if _lens_positions:
                binder_positions.update(_lens_positions)
            t_junctions = obs.get_t_junctions()
            _get_vj = getattr(obs, "get_vertex_junctions", None)
            vertex_junctions = (_get_vj() if callable(_get_vj) else [])
            t_junction_positions = _t_junction_sidecar(t_junctions)
            vertex_junction_positions = _vertex_junction_sidecar(
                vertex_junctions)
            extraction_scale = derive_extraction_scale(obs)

            def _merged_positions() -> Dict[Any, Tuple[float, ...]]:
                # The binder's completed step map: the tier's registered
                # positions with the step's own map winning on conflict
                # (the old `note_tier_positions` merge under
                # BINDER_COMPLETE_POSITION_MAP=True).
                merged = dict(anchor_positions)
                merged.update(binder_positions)
                return merged

            # 3. surround suppression
            D_v1: FrozenSet = frozenset(D_raw)
            if P.HIGHER_LENS_ENABLED:
                D_v1 = surround_suppress(
                    frozenset(D_raw), binder_positions,
                    extraction_scale)
            D_bind = set(D_v1)

            # [MISSION 6 / STEP 2] THE TRUE-KEYPOINT PLACES.
            #
            # The layer is added AFTER surround suppression, so it cannot
            # be thinned by a rule written for the tiling lenses, and each
            # detection hands the writer both its own sub-pixel position and
            # its signature.  Dark by default: with FE_KEYPOINTS off nothing
            # below runs and the graph is bit-identical by construction.
            if bool(getattr(P, "FE_KEYPOINTS", False)):
                from fixed_features.keypoints import as_detections as _kp_dets
                _kpd, _kpp = _kp_dets(obs.image_u8 if hasattr(obs, "image_u8")
                                      else image, t=t)
                D_bind |= set(_kpd)
                binder_positions.update(_kpp)

            # 4. mint the V1 pattern nodes (no edges are emitted)
            _v1_sorted = tuple(sorted(D_bind, key=_detection_sort_key))
            v1_node_ids = _mint_v1(_v1_sorted, binder_positions)
            v1_present = {(d.k, sig_hash_of(d)) for d in _v1_sorted}

            # 5. higher lens tier (transcription of Pipeline.step's tier loop)
            tier_dets: Dict[str, List[Any]] = {}
            skipped: List[str] = []
            if P.HIGHER_LENS_ENABLED:
                by_k: Dict[str, List[Any]] = defaultdict(list)
                for d in sorted(D_bind, key=_detection_sort_key):
                    by_k[d.k].append(d)
                lens_dets: List[Any] = []
                for lens_name in declared_lens_order():
                    decl = LENS_DECLARATION_BY_NAME[lens_name]
                    if decl.missing_inputs(by_k):
                        skipped.append(lens_name)
                        tier_dets[lens_name] = []
                        continue
                    # [FIX-5/FF-2] Contour reads the MERGED position map
                    # (tier registrations + step map), not binder_positions
                    # alone: orientation anchors registered by the tier
                    # itself were invisible to the geometric fallbacks.
                    out = host._run_higher_lens(
                        lens_name, t, cg, None,
                        (binder_positions if lens_name == "Junction"
                         # [B1/FF-1] CurveComplex reads the same merged
                         # map as Contour: its member/footprint anchors
                         # are tier-registered CONTOUR_PEAK anchors that
                         # the step map alone does not carry.
                         else (_merged_positions() if lens_name in ("Contour", "CurveComplex")
                               else anchor_positions)),
                        by_k, extraction_scale, obs)
                    out = (out if not _HIGHER_LENS_OUTPUT_SORTED[lens_name]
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
                                # [B8/FF-22b] a junction family's "Corner"
                                # kind must not enter by_k["Corner"]: that
                                # bucket is CornerLens' kind (class CORNER);
                                # these are class JUNCTION and already reach
                                # readers via the "Junction" alias bucket
                                # below.  Disambiguated at the bucket, not
                                # the kind string (persisted graph vocab;
                                # declarations never read "Corner").
                                if d.k not in ("Junction", "Corner"):
                                    by_k[d.k].append(d)
                            by_k["Junction"].extend(junction_alias(out))
                        else:
                            for d in out:
                                by_k[d.k].append(d)
                    if lens_name in ("EndStopped", "RegionShape", "Polarity",
                                     "TextureBoundary"):
                        lens_dets.extend(out)
                    # --- the mint choreography, per lens (the old binder's
                    # bind_intra_step call sites, minus edge emission) ---
                    if lens_name in ("BorderOwnership", "Surface"):
                        _mint_higher(out, _merged_positions())
                    elif lens_name == "Corner":
                        _mint_higher(
                            list(tier_dets.get("Contour", []))
                            + list(tier_dets.get("Junction", []))
                            + list(tier_dets.get("Peak", []))
                            + list(tier_dets.get("Chain", []))
                            + list(out), _merged_positions())
                    elif lens_name == "TextureBoundary":
                        _mint_higher(lens_dets, _merged_positions())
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
                        _mint_higher(out, _merged_positions())
                        _mint_higher(
                            list(tier_dets.get("Contour", []))
                            + list(tier_dets.get("Junction", []))
                            + list(tier_dets.get("Peak", []))
                            + list(tier_dets.get("Chain", []))
                            + list(tier_dets.get("Corner", []))
                            + list(out), _merged_positions())
                    elif lens_name == "CurveComplex":
                        _mint_higher(out, _merged_positions())
                # [Build Z9.5 F20] unconditional catch-up mint for
                # the accumulated lens_dets: above, they are minted
                # only when TextureBoundary itself runs.  A skipped
                # TextureBoundary (declared inputs missing) left
                # EndStopped/RegionShape/Polarity detections --
                # present in D_bind_all via tier_dets -- with NO
                # pattern nodes minted.  Idempotent via the
                # higher_present/v1_present guards, so the normal
                # path (TextureBoundary ran) is bit-identical.
                _mint_higher(lens_dets, _merged_positions())

        # D_bind_all, in the pipeline's fixed union order
        D_v2 = (list(tier_dets.get("Contour", []))
                + list(tier_dets.get("Junction", []))
                + list(tier_dets.get("Peak", []))
                + list(tier_dets.get("Chain", []))
                + list(tier_dets.get("Corner", []))
                + list(tier_dets.get("IllusoryContour", [])))
        # [A4] unconditional catch-up mint for the D_v2 tier (mirrors
        # the lens_dets catch-up above): pattern nodes for these
        # detections were minted only when their own lens ran in the
        # tier loop, so a skipped lens left Peak/Junction/Chain dets
        # in D_bind_all with no pattern nodes.  Idempotent via the
        # higher_present/v1_present guards in _mint_higher.  Placed
        # AFTER D_v2 is bound (not at the lens_dets catch-up site).
        _mint_higher(D_v2, _merged_positions())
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
        subgraph = observed_subgraph(
            cg, D_bind_all)
        if t_junction_positions:
            subgraph = replace(
                subgraph,
                t_junctions=frozenset(
                    (round(x, 6), round(y, 6))
                    for x, y, _c in t_junction_positions))
        # [v2.2 fix] keep only LIVE subgraph nodes, exactly like node_anchor
        # above; a pruned/stale ConceptGraph node must not leak into M70.
        node_positions = {int(n): p
                          for n, p in cg.pattern_node_position_map().items()
                          if n in subgraph.nodes}
        # [v2.2 BUG FIX] The ConceptGraph position registry only holds nodes
        # whose minting detection carried its own measured place
        # (`Detection._place_pos`, keypoint/place lenses under
        # FE_PLACE_LAYER).  Fill the missing LIVE nodes from THIS step's own
        # position maps via the node -> anchor registry
        # (`cg.pattern_node_anchor_map()`): the tier-completed map first, then
        # the tier map, then the step map -- first source wins, like the
        # registry.  `subgraph.anchor_of_node` is never touched.
        if len(node_positions) < len(subgraph.nodes):
            _node_anchor = cg.pattern_node_anchor_map()
            _anchor_maps = (_merged_positions(),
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
                "obs": obs, "cg": cg, "t": t,
                "extraction_scale": extraction_scale,
                "anchor_positions": anchor_positions,
                "binder_positions": binder_positions,
                "step_positions": _merged_positions(),
                "node_positions": node_positions,
                "D_v1": D_v1, "tier_dets": tier_dets,
                "t_junction_positions": list(t_junction_positions),
                "vertex_junction_positions": list(vertex_junction_positions),
                "v1_node_ids": dict(v1_node_ids),
                "higher_node_ids": dict(higher_node_ids),
                "skipped": list(skipped),
            })
    finally:
        pass

    provider = make_signature_provider(cg)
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
    return ImageGraph(
        name=name,
        subgraph=subgraph,
        sigs=sigs,
        node_anchor={n: anchor_map.get(n) for n in subgraph.nodes
                     if n in anchor_map},
        node_positions=node_positions,
        det_counts=counts,
        skipped_lenses=skipped,
        n_t_junctions=len(t_junctions or ()),
        t_junction_positions=t_junction_positions,
        vertex_junction_positions=vertex_junction_positions,
        n_vertex_junctions=len(vertex_junction_positions),
        v1_dets=sorted(((d.k, d.alpha, float(d.z), d.scale) for d in D_v1),
                       key=repr),
        seconds=time.time() - t_start,
    )


def without_classes(graph: ImageGraph, classes: Sequence[str]) -> ImageGraph:
    """Return a view with the named signature classes and their edges removed."""
    drop = set(classes)
    sub = graph.subgraph
    nodes = frozenset(n for n in sub.nodes
                      if n not in graph.sigs or graph.sigs[n][1].class_ not in drop)
    edges = frozenset(e for e in sub.edges if e[0] in nodes and e[1] in nodes)

    def restrict(mapping, keys):
        return {k: v for k, v in mapping.items() if k in keys}

    return replace(
        graph,
        subgraph=replace(sub, nodes=nodes, edges=edges,
                         edge_params=restrict(sub.edge_params, edges),
                         weights=restrict(sub.weights, edges),
                         node_weights=restrict(sub.node_weights, nodes),
                         anchor_of_node=restrict(sub.anchor_of_node, nodes),
                         signature_overrides=restrict(sub.signature_overrides, nodes)),
        sigs=restrict(graph.sigs, nodes),
        node_anchor=restrict(graph.node_anchor, nodes),
        node_positions=restrict(graph.node_positions, nodes),
    )

```

### `fixed_features/cache.py:1-118`

```python
"""Local graph cache keyed by image content, settings, and writer sources."""
from __future__ import annotations

import copy
import hashlib
import os
import pickle
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from contracts.digests import settings_digest, source_digest
from fixed_features.build import ImageGraph, build_graph
from fixed_features.recipe import ensure_recipe

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = Path(os.environ.get("PERCEPT_GRAPH_CACHE", ROOT / ".cache" / "graphcache"))
#: [A1] writer-relevant source dirs (post-flatten layout).  The
#: pre-flatten names hashed only "<missing>" placeholders, so the
#: frontend digest never moved when writer code changed and stale
#: cached graphs survived code edits.
_SOURCE_DIRS = ("fixed_features", "contours_ownership", "enclosure", "contracts")
_SOURCE_FILES: tuple = ()


def frontend_source_digest(root: Path = ROOT) -> str:
    """Identify the entire graph writer, independent of matcher source."""
    sources = list(_SOURCE_FILES)
    for folder in _SOURCE_DIRS:
        sources.extend(p.relative_to(root).as_posix() for p in (root / folder).glob("*.py"))
    return source_digest(root, sources)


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
        pass

    image = np.frombuffer(pixels, dtype=np.dtype(dtype)).reshape(shape)
    graph = build_graph(image, key[:12])
    cache_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache_dir, suffix=".tmp", delete=False) as fh:
        tmp = Path(fh.name)
        try:
            pickle.dump(graph, fh, protocol=4)
            fh.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return graph


def _copy_graph(graph: ImageGraph) -> ImageGraph:
    """Shallow-copy a cached graph's top-level mutable containers.

    [A1] The LRU/disk master must never escape: callers (load_view's
    without_classes, placemap, tests) were free to mutate the shared
    object's dicts/lists in place.  Scalars and the frozen-set
    subgraph structure are shared; every dict/list field is copied
    (det_counts one level deep), as is subgraph.edge_params."""
    g = copy.copy(graph)
    g.sigs = dict(graph.sigs)
    g.node_anchor = dict(graph.node_anchor)
    g.node_positions = dict(graph.node_positions)
    g.det_counts = {k: dict(v) for k, v in graph.det_counts.items()}
    g.skipped_lenses = list(graph.skipped_lenses)
    g.t_junction_positions = list(graph.t_junction_positions)
    g.vertex_junction_positions = list(graph.vertex_junction_positions)
    g.v1_dets = list(graph.v1_dets)
    if graph.subgraph is not None:
        sg = copy.copy(graph.subgraph)
        # [A3] copy EVERY mutable Subgraph dict: previously only
        # edge_params was copied, so caller mutation of weights /
        # node_weights / anchor_of_node / signature_overrides on a
        # returned graph silently corrupted the cached master.
        for _fld in ("edge_params", "weights", "node_weights",
                     "anchor_of_node", "signature_overrides"):
            if hasattr(sg, _fld):
                setattr(sg, _fld, dict(getattr(graph.subgraph, _fld)))
        g.subgraph = sg
    return g


def get_or_build(image: np.ndarray) -> ImageGraph:
    """Return a cached graph or build it from the supplied image.

    [A1] Always returns a container copy; the cached master object
    stays pristine (identity ``is`` is no longer guaranteed)."""
    image = np.ascontiguousarray(image)
    return _copy_graph(_read_or_build(Path(CACHE_DIR), key_for(image),
                                      image.shape, image.dtype.str,
                                      image.tobytes()))

```

### `fixed_features/chain_lens.py:1-487`

```python
"""fixed_features/chain_lens.py -- [A5] ChainLens.

Groups the continuous contour field's peaks into chains via
`perception.chain_formation.form_chains` and emits one PEAK_CHAIN detection
per chain, with rho roles linking it to its member CONTOUR_PEAKs.

Why this exists
---------------
`form_chains` returns (indices, is_ring) tuples. A bare tuple is not visible
to the graph: this lens emits a canonical chain detection with explicit
membership roles. PeakLens owns member peak detections; the Binder resolves
those roles into containment edges (container -> member).

Anchor scheme
-------------
Peak and chain anchors are computed from their index in the field output, so
any lens can reference one without a lookup table:

    peak  i            -> PEAK_ANCHOR_BASE + i
    chain ordinal k    -> PEAK_ANCHOR_BASE + CHAIN_ANCHOR_OFFSET + k

PEAK_ANCHOR_BASE is far above any pipeline-internal anchor counter, so the
field's anchors cannot collide with region anchors or binder synthesised
anchors.

Signature (arity 6, registered in core/registries.py)
----------------------------------------------------
    0 n_peaks_bin          graded  0..15   min(15, len(members))
    1 mean_theta_bin       circular 12     circular mean of member thetas
    2 theta_var_bin        graded  0..7    1 - |R_bar| bounded circular spread
    3 closure_bin          binary          from form_chains' ring flag
    4 curvature_summary_bin graded 0..7    mean |signed_curvature|
    5 length_bin           graded  0..7    total length / (8 * median_wavelength)

Slot 1 is circular: CONTOUR_PEAK's theta axis is pi-periodic, so the mean is
computed on doubled angles and folded back, and the bin is taken modulo 12 to
satisfy the registry's N/2 range convention (range 6.0 over cycle 12).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import contracts._text as P
from contracts.registries import ABSENT, POPULATION_SLOTS, quantise
from contracts.types import Detection, TypedSignature
from contours_ownership.chain_formation import form_chains
from fixed_features.peak_lens import field_for_observation
from fixed_features.derived_base import (  # noqa: F401
    HigherLens,
)

K_CHAIN = "PEAK_CHAIN"
CLASS_CHAIN = "PEAK_CHAIN"
RELATION_CHAIN = "CHAIN_PROFILE"

# arity-6 slot bin counts
N_PEAKS_BINS = 16        # slot 0 max, clipped to 15
N_THETA_BINS = 12        # slot 1: circular bins over [0, pi)
N_VAR_BINS = 8           # slot 2 max, clipped to 7
N_CURV_BINS = 8          # slot 4 max, clipped to 7
N_LEN_BINS = 8           # slot 5 max, clipped to 7

# length normalisation: a full chain of 8 wavelengths fills the top bin.
LEN_FULL_WAVELENGTHS = 8.0


def _circular_mean_theta(thetas: List[float]) -> Optional[float]:
    """Circular mean of orientations on the pi-periodic axis, in [0, pi).

    Doubling maps each orientation onto the 2*pi circle, where an ordinary
    mean is well defined, then halving folds back to the orientation axis.
    Returns None when no member has a usable theta.
    """
    if not thetas:
        return None
    s = sum(math.sin(2.0 * t) for t in thetas)
    c = sum(math.cos(2.0 * t) for t in thetas)
    if abs(s) < 1e-12 and abs(c) < 1e-12:
        return None
    mean = 0.5 * math.atan2(s, c)
    return mean % math.pi


def _circular_spread_bin(thetas: List[float]) -> int:
    """Circular spread of orientations mapped to 0..7.

    Uses the resultant length R_bar of the doubled angles: R_bar == 1 means
    all members agree, 0 means uniformly spread. `1 - R_bar` is therefore a
    0..1 concentration-to-uniform measure, which is what the bin encodes.
    Falls back to 0 (tightly grouped) for a degenerate empty-or-opposing set.
    """
    if not thetas:
        return 0
    s = sum(math.sin(2.0 * t) for t in thetas) / len(thetas)
    c = sum(math.cos(2.0 * t) for t in thetas) / len(thetas)
    r_bar = math.hypot(s, c)
    spread = 1.0 - r_bar
    if not math.isfinite(spread):
        return 0
    spread = min(1.0, max(0.0, spread))
    q = int(spread * N_VAR_BINS)
    return min(N_VAR_BINS - 1, max(0, q))



def _clip_bin(value: Any, n_bins: int, lo: float = 0.0,
              hi: float = 1.0) -> int:
    """Clip a float into [lo, hi] and bin it into n_bins slots."""
    # [Audit-2] bool is an int subclass (True would bin as 1.0) and a
    # degenerate span has no bins to land in: both read as 0, matching
    # corner_lens._clip_bin.
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or hi <= lo or not math.isfinite(float(value)):
        return 0
    v = min(hi, max(lo, float(value)))
    q = int(math.floor((v - lo) / ((hi - lo) / float(n_bins))))
    return min(n_bins - 1, max(0, q))


def _peak_anchor(index: int) -> int:
    return int(P.PEAK_ANCHOR_BASE) + int(index)


def _chain_anchor(ordinal: int) -> int:
    return int(P.PEAK_ANCHOR_BASE) + int(P.CHAIN_ANCHOR_OFFSET) + int(ordinal)


class ChainLens(HigherLens):
    """[A5] Field peak chains. Emits PEAK_CHAIN detections.

    Reads the continuous contour field (peaks + end-stop), groups its peaks
    into chains with perception.chain_formation.form_chains, and emits one
    PEAK_CHAIN per chain with member roles pointing at the member peaks'
    computed anchors. Members are consumed by the Binder's
    `_run_peak_chain_orientation`, which turns them into CONTOUR_ORIENTATION
    containment edges.
    """

    def __init__(self) -> None:
        super().__init__()
        self._candidates_evaluated = 0
        self._field_rebuilt = 0
        self._no_luminance = 0
        self._field_missing = 0

    def get_diagnostics(self) -> Dict[str, int]:
        return {
            "emitted_total": self._emitted_total,
            "candidates_evaluated": self._candidates_evaluated,
            "field_rebuilt": self._field_rebuilt,
            "field_missing": self._field_missing,
        }

    # -- field access -----------------------------------------------------
    def _field_output(self, observation: Any,
                      luminance: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """Consume V1's cached field, or compute one on direct invocation."""
        cached = (getattr(observation, "_contour_field_cache", None)
                  if observation is not None else None)
        if not isinstance(cached, dict):
            self._field_rebuilt += 1
        field = field_for_observation(observation, luminance)
        if field is None:
            self._field_missing += 1
        return field

    @staticmethod
    def _median_wavelength(field: Dict[str, Any]) -> Optional[float]:
        """Median wavelength of the field's spatial-frequency band."""
        sfs = field.get("sfs")
        if sfs is None:
            return None
        arr = np.asarray(sfs, dtype=np.float64).ravel()
        if arr.size == 0:
            return None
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

        field = self._field_output(observation, luminance=luminance)
        if field is None:
            return []

        peaks: List[Dict[str, Any]] = list(field.get("peaks") or [])
        if not peaks:
            # [A2/CO-R5] no chains this frame -> no cut contacts for
            # this observation (authoritative empty carry).
            if observation is not None:
                try:
                    observation._t_contacts_from_cuts = []
                except (AttributeError, TypeError):  # [C2/FF-21] setattr on a foreign observation object
                    pass
            return []

        median_wl = self._median_wavelength(field)
        if median_wl is None:
            return []

        try:
            # [Q1] The geometric, corner, end-stop and link-support rules all
            # come from the field the peaks were extracted from, so the
            # integration array and the spatial frequencies travel with the
            # call. Without them the support rule is skipped and recall is
            # whatever the geometric rules alone give.
            # [AF RE-DERIVATION, Round 6] Link support reads the DRIVING
            # (pre-facilitation) field: the association field is modulatory and
            # must not inflate the support statistic, which is a ratio of
            # evidence along the segment to endpoint evidence.
            support_field = field.get("integration_driving")
            if support_field is None:
                support_field = field["integration"]
            from fixed_features.derived_common import endstopped_map_for
            emap = endstopped_map_for(observation)
            # [R-D3] The chord gate's evidence is the endstopped map from
            # `endstopped_map_for` (the matched-orientation endstopped map's
            # rel_best plane + open-side sign, computed once per observation).
            # When the observation carries no Gabor complex cache
            # (region-construction path) the chord gate abstains — every
            # candidate pair passes.
            # [C] The CONTINUOUS orientation per peak, read from the
            # field's own energy envelope. It goes to the chain's
            # ALIGNMENT rule (so the 35-degree tolerance is applied to a
            # graded angle, not a 15-degree argmax) and to the chain's
            # circular mean and spread.
            orientations = None
            try:
                from contours_ownership.chain_formation import continuous_orientations
                _cplx = field.get("complex")
                if _cplx is not None:
                    # [B38] `sfs` selects the field's median-wavelength channel:
                    # the peak's own `sf_idx` is the argmax of the RAW
                    # integration over scales and is the coarsest channel for
                    # every peak, where a neighbouring structure inside the
                    # filter's support decides the orientation.
                    orientations = continuous_orientations(
                        np.asarray(_cplx, dtype=np.float64), peaks,
                        sfs=np.asarray(field["sfs"], dtype=np.float64))
            except (ValueError, TypeError, IndexError, KeyError):
                # [B6d] NARROW exceptions: a malformed complex/peak set
                # abstains on orientations; anything else is a bug and
                # must propagate instead of being swallowed here.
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
                member_thetas = [float(orientations[i]) for i in members]
            else:
                member_thetas = [float(peaks[i].get("theta", 0.0))
                                 for i in members]
            slot0 = float(min(15, len(members)))

            # Slot 1: circular mean folded onto the 12-bin orientation axis.
            # [B6d] ALIGNED with the registered PEAK_CHAIN slot-1 spec and
            # the theta_dist population axis (12 circular bins over pi;
            # the registered span is bin-position space), so the bin is
            # quantise()d through the spec -- the same convention the
            # theta_dist mixture centres use.  A MISSING mean (opposing
            # member thetas cancel, _circular_mean_theta -> None)
            # abstains as ABSENT; it used to fabricate bin 0 (theta = 0).
            mean_theta = _circular_mean_theta(member_thetas)
            if mean_theta is None:
                slot1 = float(ABSENT)
            else:
                _pc_specs = POPULATION_SLOTS.get(CLASS_CHAIN) or ()
                _slot1_spec = _pc_specs[1] if len(_pc_specs) > 1 else None
                if _slot1_spec is not None:
                    slot1 = float(quantise(
                        _slot1_spec,
                        (mean_theta / math.pi) * N_THETA_BINS))
                else:
                    # [B6/FF-18] +1e-9 restored (dropped in bcb1a96):
                    # the field emits channel angles EXACTLY on bin
                    # boundaries; float dust just below a boundary
                    # would floor into the bin underneath.
                    slot1 = float(int(math.floor(
                        mean_theta * N_THETA_BINS / math.pi + 1e-9))
                        % N_THETA_BINS)

            # Slot 2: circular spread (0 = all members agree).
            slot2 = float(_circular_spread_bin(member_thetas))

            # Slot 3: closure flag from form_chains.
            # [P1-7] THE CLOSURE IS TOPOLOGICAL, NOT A GRADIENT. "Open" and
            # "closed" are two states of a property, not two points on a
            # scale: there is no quantity between them, so the slot stays a
            # FLAG (0 open, 1 closed) and is never dressed up as a
            # gradient. The graded companion of a chain is the ENSEMBLE's
            # evidence (the member orientation distribution, the member
            # curvature mixture, the normalised length), which the
            # population carries; the closure is a separate, binary fact.
            # [A5] The population layout (core.registries.POPULATION_AXES)
            # declares a two-level `closure` axis for it, and this writer
            # fills it below with the ONE-HOT activity of the level the
            # chain has.  It used to write three axes against that
            # four-axis layout, so every chain comparison fell back to the
            # aligned (skip-the-missing-axis) path.
            slot3 = 1.0 if is_ring else 0.0

            # Slot 4: mean |signed curvature| over members.
            curv_vals = []
            for i in members:
                v = peaks[i].get("signed_curvature", 0.0)
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    curv_vals.append(abs(float(v)))
            curv_mean = (sum(curv_vals) / len(curv_vals)) if curv_vals else 0.0
            slot4 = float(_clip_bin(curv_mean, N_CURV_BINS, 0.0, 1.0))

            # Slot 5: total chain length, in units of 8 wavelengths.
            # [B6d] measured on the peaks' SUBPIXEL positions (x_sub/
            # y_sub) when the field carries them -- the integer pixel
            # coords quantise short chains to the pixel grid.
            def _peak_xy(pk: Dict[str, Any]) -> Tuple[float, float]:
                xs, ys = pk.get("x_sub"), pk.get("y_sub")
                if (isinstance(xs, (int, float)) and not isinstance(xs, bool)
                        and isinstance(ys, (int, float))
                        and not isinstance(ys, bool)
                        and math.isfinite(float(xs))
                        and math.isfinite(float(ys))):
                    return float(xs), float(ys)
                return float(pk.get("x", 0)), float(pk.get("y", 0))

            length = 0.0
            for a, b in zip(members, members[1:]):
                ax_, ay_ = _peak_xy(peaks[a])
                bx_, by_ = _peak_xy(peaks[b])
                length += math.hypot(bx_ - ax_, by_ - ay_)
            if is_ring and len(members) >= 3:
                # The closing chord members[-1] -> members[0] is a real
                # arc of the chain: leaving it out shortchanges ring reach.
                ax_, ay_ = _peak_xy(peaks[members[-1]])
                bx_, by_ = _peak_xy(peaks[members[0]])
                length += math.hypot(bx_ - ax_, by_ - ay_)
            len_frac = length / (LEN_FULL_WAVELENGTHS * median_wl)
            slot5 = float(_clip_bin(len_frac, N_LEN_BINS, 0.0, 1.0))

            # [POPULATION CODING] The ensemble is a break-stable DISTRIBUTION of
            # evidence, not one collapsed number: the orientation axis holds the
            # mixture of member orientations (so a spread-out chain is faithful),
            # the curvature axis the mixture of member |curvature|, and the length
            # axis a bump on the normalised length. Bins above stay the index.
            from contracts.population import soft_bump_bins, mixture_bins
            from contracts.registries import population_axis
            # [U22] distributions stay distributions (a mixture per axis is
            # the right construct for an ensemble); what changes is that each
            # axis is fetched BY NAME, not by its index in the layout.
            _ax_theta = population_axis(CLASS_CHAIN, "theta_dist")
            _ax_curv = population_axis(CLASS_CHAIN, "curvature")
            _ax_len = population_axis(CLASS_CHAIN, "length")
            _ax_closure = population_axis(CLASS_CHAIN, "closure")
            if _ax_theta is None or _ax_curv is None or _ax_len is None:
                population = ()
            else:
                theta_centers = [((t % math.pi) / math.pi) * N_THETA_BINS
                                 for t in member_thetas]
                curv_centers = [min(1.0, v) * (N_CURV_BINS - 1) for v in curv_vals]
                population = (
                    mixture_bins(theta_centers, _ax_theta),
                    mixture_bins(curv_centers, _ax_curv),
                    soft_bump_bins(min(1.0, max(0.0, len_frac)) * (N_LEN_BINS - 1),
                                   _ax_len),
                )
                if _ax_closure is not None:
                    # [A5] Closure is topological: the chain returns to its
                    # start (level 1) or it does not (level 0).  There is no
                    # quantity between the two, so the activity is one-hot,
                    # not a tuning bump: two chains of the same level
                    # overlap at 1.0, a closed and an open chain at 0.0.
                    _level = 1 if is_ring else 0
                    population = population + (tuple(
                        1.0 if j == _level else 0.0
                        for j in range(_ax_closure.n_bins)),)

            sigma = TypedSignature(
                kind="CANONICAL",
                class_=CLASS_CHAIN,
                relation=RELATION_CHAIN,
                quantized=(slot0, slot1, slot2, slot3, slot4, slot5),
                population=population,
            )

            anchor = _chain_anchor(ordinal)

            # Member roles: the anchor scheme is index-derived, so the role
            # target is computable by any consumer without a lookup table.
            rho: Tuple[Tuple[str, Any, int, str], ...] = (
                ("entity", anchor, 0, "+"),
            )
            rho += tuple(
                ("member", _peak_anchor(i), k, "+")
                for k, i in enumerate(members)
            )

            if isinstance(anchor_positions, dict):
                xs = [float(peaks[i].get("x", 0.0)) for i in members]
                ys = [float(peaks[i].get("y", 0.0)) for i in members]
                anchor_positions[anchor] = (
                    sum(xs) / len(xs), sum(ys) / len(ys),
                )

            emitted.append(
                Detection(
                    k=K_CHAIN,
                    source_layer=1,
                    scale=0,
                    sigma=sigma,
                    alpha=anchor,
                    z=1.0,
                    t=t,
                    rho=rho,
                )
            )

        self._emitted_total += len(emitted)
        return emitted


if __name__ == "__main__":
    import sys

    def _selftest() -> int:
        import fixed_features.observation_2d as obs_mod

        img = np.zeros((64, 64, 3), dtype=np.float32)
        for i in range(8, 56):
            img[32, i, 0] = 1.0
        obs = obs_mod.Observation2D.from_image(
            img, contours=None, rich=False
        )
        lens = ChainLens()
        dets = lens.step(0, None, None, {}, None, {}, observation=obs)
        print("emitted=%d diagnostics=%s"
              % (len(dets), lens.get_diagnostics()))
        for d in dets[:3]:
            print(" ", d.sigma.quantized, "rho=%d" % len(d.rho))
        return 0

    sys.exit(_selftest())

```

### `fixed_features/corner_lens.py:1-280`

```python
"""fixed_features/corner_lens.py -- [Phase 1] CornerLens.

Emits one CORNER typed node per LOCAL TURN-ANGLE EXTREMUM along a boundary
chain. This is the corners arm of the Phase 1 singular-point representation:
junctions (`JunctionLens`) and end-stops (`EndStoppedLens`) already exist as
typed nodes; corners existed only as `CONTOUR` slot 5 (`corner_count_bin`), a
summary, never a node.

DERIVED FROM THE CONTINUOUS FIELD + CHAIN RELATIONS, NOT THE SHOCK GRAPH. The
lens reads the PEAK_CHAIN detections that `ChainLens` formed from the
continuous contour field's peaks (perception/chain_formation.form_chains) and
walks each chain's member order; a corner is a member whose tangent turn to its
chain neighbours is at least as sharp as both of theirs (a turn-ANGLE extremum)
and exceeds `CORNER_MIN_TURN`. Nothing here touches the dead shock structure.

Signature (arity 4, registered in core/registries.py):
    0 turn_mag_bin   graded 0..7   |signed turn| over [0, pi]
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

import contracts._text as P
from contracts.hashing import _detection_sort_key, clamp
from contracts.registries import population_from_values
from contracts.types import (  # noqa: F401
    Detection,
    TypedSignature,
)
from fixed_features.derived_base import HigherLens
from contours_ownership.chain_polylines import (
    chain_is_closed,
    order_ring_positions,
)

K_CORNER = "Corner"
CLASS_CORNER = "CORNER"
RELATION_CORNER = "CORNER_PROFILE"

#: slot 1 is a circular orientation axis with a 12-bin cycle over [0, pi).
N_ORIENT_BINS = 12
#: graded slot bin count (slots 0, 2, 3).
N_GRADED_BINS = 8
#: Arm length that fills the top scale bin, in wavelengths.
CORNER_FULL_ARM_WAVELENGTHS = 8.0


def _clip_bin(value: float, n_bins: int, lo: float, hi: float) -> int:
    """Clip `value` into [lo, hi] and floor-bin it into n_bins slots."""
    if not math.isfinite(value) or hi <= lo:
        return 0
    v = min(hi, max(lo, value))
    q = int(math.floor((v - lo) / ((hi - lo) / float(n_bins))))
    return min(n_bins - 1, max(0, q))


def _corner_anchor(ordinal: int) -> int:
    return int(P.PEAK_ANCHOR_BASE) + int(P.CORNER_ANCHOR_OFFSET) + int(ordinal)


def _turn_and_bisector(a: Tuple[float, float],
                       b: Tuple[float, float],
                       c: Tuple[float, float]) -> Tuple[float, float]:
    """(signed turn, bisector orientation) at vertex b.

    `signed_turn` is the angle from the incoming step (a->b) to the outgoing
    step (b->c) in (-pi, pi]; `bisector` is the orientation of the external
    angle bisector (the direction a corner "opens" toward) folded onto
    [0, pi). A straight vertex has an ill-defined bisector, so it falls back
    to the tangent direction rotated +90 deg; its turn is ~0 and it is not a
    corner anyway.
    """
    v1x, v1y = b[0] - a[0], b[1] - a[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0, 0.0
    turn = math.atan2(v1x * v2y - v1y * v2x, v1x * v2x + v1y * v2y)
    # External-angle bisector: from b toward a, plus from b toward c.
    e1x, e1y = -v1x / n1, -v1y / n1
    e2x, e2y = v2x / n2, v2y / n2
    bx, by = e1x + e2x, e1y + e2y
    bn = math.hypot(bx, by)
    if bn < 1e-9:
        bx, by = -v1y / n1, v1x / n1
    return turn, math.atan2(by, bx) % math.pi


class CornerLens(HigherLens):
    """[Phase 1] Boundary corners as typed nodes (chain turn extrema)."""

    def __init__(self) -> None:
        super().__init__()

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

        # [B6d] arm lengths are denominated in the bank's own MEDIAN
        # WAVELENGTH (from the observation's cached Gabor scales), so
        # the scale slot saturates at the same physical arm length at
        # any resolution; the caller's extraction_scale is only the
        # fallback when no scales can be read.
        arm_scale = float(extraction_scale) if extraction_scale else 0.0
        try:
            from fixed_features.peak_lens import sfs_for_observation
            _mx = 0.0
            _my = 0.0
            for _p in (anchor_positions or {}).values():
                try:
                    _mx = max(_mx, abs(float(_p[0])))
                    _my = max(_my, abs(float(_p[1])))
                except (TypeError, IndexError, ValueError):
                    continue
            _shape = ((int(math.ceil(_my)) + 1, int(math.ceil(_mx)) + 1)
                      if (_mx > 0.0 or _my > 0.0) else None)
            _sfs = sfs_for_observation(observation, _shape)
            if _sfs is not None:
                _wls = sorted(1.0 / max(float(s), 1e-6) for s in _sfs
                              if math.isfinite(float(s)))
                if _wls:
                    _m = len(_wls)
                    _med = (_wls[_m // 2] if _m % 2 else
                            0.5 * (_wls[_m // 2 - 1] + _wls[_m // 2]))
                    if math.isfinite(_med) and _med > 0.0:
                        arm_scale = float(_med)
        except (ValueError, TypeError, AttributeError):
            pass

        min_turn = float(P.CORNER_MIN_TURN)
        emitted: List[Detection] = []
        ordinal = 0
        for det in chains:
            members = [r[1] for r in (getattr(det, "rho", ()) or ())
                       if len(r) >= 2 and r[0] == "member"]
            pts: List[Tuple[float, float]] = []
            ok = True
            for m in members:
                p = anchor_positions.get(m)
                if p is None or len(p) < 2:
                    ok = False
                    break
                # [A7/FF-22a] a NaN/inf coordinate abstains the chain
                # instead of poisoning every downstream turn angle.
                try:
                    _px, _py = float(p[0]), float(p[1])
                except (TypeError, ValueError):
                    ok = False
                    break
                if not (math.isfinite(_px) and math.isfinite(_py)):
                    ok = False
                    break
                pts.append((_px, _py))
            if not ok or len(pts) < 3:
                continue
            self._candidates_evaluated += 1

            q = getattr(getattr(det, "sigma", None), "quantized", None) or ()
            closed = chain_is_closed(det)
            n = len(pts)
            if closed:
                # [F5] A closed chain's members arrive in INDEX order -- a
                # zig-zag through the ring -- so every turn computed on
                # them described the member numbering, not the contour.
                # The traversal order is recovered from the geometry.
                order = order_ring_positions(pts, list(range(n)),
                                      link_order=list(range(n)))
                if order:
                    pts = [pts[i] for i in order]
                    members = [members[i] for i in order]
            if closed:
                idx_range = range(n)          # every member, wrapping
            else:
                idx_range = range(1, n - 1)   # endpoints have no both-sides turn

            turns: Dict[int, Tuple[float, float]] = {}
            for k in idx_range:
                a = pts[(k - 1) % n]
                b = pts[k % n]
                c = pts[(k + 1) % n]
                turns[k] = _turn_and_bisector(a, b, c)

            for k, (turn, bisector) in turns.items():
                mag = abs(turn)
                if mag < min_turn:
                    continue
                # Turn-ANGLE extremum: at least as sharp as BOTH chain
                # neighbours. Non-strict, so a regular polygon (all turns
                # equal) keeps every vertex as a corner while a vertex tucked
                # beside a sharper one is suppressed.
                prev = turns.get((k - 1) % n)[0] if closed or k - 1 in turns else None
                nxt = turns.get((k + 1) % n)[0] if closed or k + 1 in turns else None
                nb = [abs(v) for v in (prev, nxt) if v is not None]
                if nb and mag < max(nb):
                    continue
                prom = mag - (max(nb) if nb else 0.0)

                turn_bin = float(_clip_bin(mag, N_GRADED_BINS, 0.0, math.pi))
                orient_bin = float(
                    int(math.floor(bisector * N_ORIENT_BINS / math.pi))
                    % N_ORIENT_BINS)
                prom_bin = float(_clip_bin(prom, N_GRADED_BINS, 0.0, math.pi / 2.0))
                if arm_scale > 0.0:
                    a = pts[(k - 1) % n]
                    b = pts[k % n]
                    c = pts[(k + 1) % n]
                    arm = min(math.hypot(b[0] - a[0], b[1] - a[1]),
                              math.hypot(c[0] - b[0], c[1] - b[1]))
                    arm_frac = arm / (CORNER_FULL_ARM_WAVELENGTHS * arm_scale)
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
                        quantized=slots,
                        population=pop,
                    ),
                    alpha=anchor,
                    z=float(clamp(mag / math.pi, 0.0, 1.0)),
                    t=t,
                    rho=(("entity", anchor, 0, "+"),
                         ("chain", getattr(det, "alpha", None), 0, "+"),
                         ("vertex", members[k % n], int(k), "+")),
                ))

        self._emitted_total += len(emitted)
        return emitted


```

### `fixed_features/derived_base.py:1-323`

```python
"""fixed_features/derived_base.py -- extracted from derived.py
(Move 3.5).

MOVE ONLY: whole top-level statements, verbatim.
"""
from __future__ import annotations

import math

import numpy as np
from typing import Any, Dict, List, Optional, Tuple
import contracts._text as P
from contracts.hashing import (  # noqa: F401
    clamp,
    hash_64,
    serialize_int,
    serialize_tuple,
)
from contracts.quantize import (  # noqa: F401
    q_linear,
)
from fixed_features.derived_common import (  # noqa: F401
    _endstopped_fp,
    compute_endstopped_map,
)
from contracts.types import (  # noqa: F401
    Detection,
    TypedSignature,
)
from contracts.registries import POPULATION_SLOTS, population_from_values, quantise  # noqa: F401

# [B7] the ENDSTOPPED unit table, by name: the lens's bins are quantise()d
# through these specs so the lookup key and the graded population name
# the same measurements (the ends slot is a lookup_key and stays direct).
_ENDSTOPPED_SPEC = {s.name: s for s in POPULATION_SLOTS["ENDSTOPPED"]}

class HigherLens:
    """Base class for all higher lenses. Each subclass initializes its
    per-instance counters in __init__ and implements step()."""

    def __init__(self) -> None:
        self._emitted_total: int = 0
        self._skipped_no_position: int = 0
        self._skipped_no_content: int = 0
        self._skipped_no_color: int = 0
        self._skipped_no_size: int = 0
        self._skipped_no_component: int = 0
        # [PHASE F] Content detections excluded from Part pooling by the
        # BorderOwnership figure-ground gate (ground side of a boundary).
        self._skipped_ground_side: int = 0
        # [PHASE B] Step 5. Candidates that passed every structural pre-check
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
        return {
            "emitted_total": self._emitted_total,
            "skipped_no_position": self._skipped_no_position,
            "skipped_no_content": self._skipped_no_content,
            "skipped_no_color": self._skipped_no_color,
            "skipped_no_size": self._skipped_no_size,
            "skipped_no_component": self._skipped_no_component,
            "skipped_ground_side": self._skipped_ground_side,
        }

class EndStoppedLens(HigherLens):
    """[D1] Hypercomplex (End-Stopped) Lens.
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
        if thetas is None or sfs is None:
            return []

        from scipy.ndimage import maximum_filter

        gmax = float(Eg.max()) if Eg.size > 0 else 0.0
        if gmax < 1e-6:
            return []

        # [M57 / 3.2] WHICH LENGTH WAS THE CONSTANT.  The end-stopped flank length is
        # `L_opt = kappa * GABOR_SIGMA_X_FRAC / sf`, i.e. it is already expressed in units of
        # the BANK's kernel, and the bank is built at `_front_end_scale(h, w)` -- so the FLANK
        # already tracks the frame and multiplying kappa by that scale again would make the
        # receptive field shrink as the image grows.
        #
        # The NMS WINDOW and the rim are the pixel quantities: `L_px = kappa * 3` is a constant
        # 4.5 px whatever the frame, so at 128 px the window suppressed a 3x3 region of an object
        # that occupies half the image, while at 512 it was a 4.5 px speck on an object ten times
        # larger and every ripple of the response survived.  Measured on one synthetic object at
        # 128/256/512 px, terminations per object: constant window 43 / 218 / 410 (2.0x more at
        # 512 than at 128); window scaled with the frame 266 / 218 / 146 (1.8x the other way);
        # window scaled and rim NOT scaled (the rim is a border guard, a pixel safety margin, not
        # a property of the object) 154 / 218 / 155.  That last one is the fix.
        _fe_scale = 1.0
        try:
            from contours_ownership.contour_field import front_end_scale as _fes
            _h, _w = int(Eg.shape[-2]), int(Eg.shape[-1])
            _fe_scale = float(_fes(_h, _w))
        except (ImportError, AttributeError, TypeError, ValueError):  # pragma: no cover - defensive  # [C2/FF-21]
            _fe_scale = 1.0
        # THE NMS WINDOW AND THE RIM ARE DIFFERENT KINDS OF QUANTITY.  The window is how
        # far apart on the OBJECT two terminations must be, so it is the flank length times
        # the frame scale; the rim is a BORDER GUARD -- a safety margin from the pad band,
        # a pure pixel count -- so it is the flank length alone, unscaled.  Scaling both was
        # measured (one synthetic object at 128/256/512 px): 0.67 / 1.00 / 3.11 relative
        # terminations, i.e. it moved the problem instead of fixing it; the window alone
        # gives 1.22 / 1.00 / 0.67, and the two effects are what the combined 2.04 / 1.00 /
        # 1.41 was.  What remains is the discrete peak map (a 3 px window on a 512 px frame
        # cannot resolve the object's own 4-px-apart ripples), which this lens does not own:
        # the FIELD's peak extraction decides it.
        _kappa = float(P.ENDSTOP_FLANK_KAPPA)

        # [A4] memoised map (shared with the chord gate): one compute
        # per observation instead of recomputing here; the cached
        # rel_best uses the identical max-combination formula.
        # [FIX-4] the memo is honoured only when BOTH caches are seeded
        # (the chord gate via endstopped_map_for seeds both).  Otherwise
        # compute through this module's compute_endstopped_map seam --
        # the pre-A4 call site -- and seed both caches.  The old code
        # called endstopped_map_for unconditionally and returned []
        # when it produced None, making the compute branch dead and
        # breaking any caller/test that patches the seam (the A4
        # endstopped test failure): a fresh observation double has no
        # seeded cache, so the memo path computed the REAL map and the
        # patched evidence never reached the lens.
        _rel = getattr(observation, "_endstopped_rel_cache", None)
        _cached = getattr(observation, "_endstopped_map_cache", None)
        # [A7/FF-22a] memo honoured only on fingerprint match (same
        # Eg/thetas/kappa/double-ratio the map was computed from).
        _fp = _endstopped_fp(Eg, thetas, _kappa)
        if getattr(observation, "_endstopped_map_fp", None) != _fp:
            _rel = None
            _cached = None
        if _rel is not None and _cached is not None:
            rel_best, side = _cached[0], _cached[1]
            rel_s, rel_d = _rel
        else:
            rel_s, rel_d, side = compute_endstopped_map(
                Eg, thetas, sfs, kappa=_kappa)
            # identical combination to endstopped_map_for (derived_common)
            rel_best = np.where(rel_d >= P.ENDSTOP_DOUBLE_RATIO * rel_s,
                                rel_d, rel_s)
            try:
                observation._endstopped_map_fp = _fp
                observation._endstopped_rel_cache = (rel_s, rel_d)
                observation._endstopped_map_cache = (
                    np.ascontiguousarray(rel_best),
                    np.ascontiguousarray(side), list(thetas),
                    np.ascontiguousarray(Eg))
            except Exception:                                  # pragma: no cover
                pass

        # [B7] TWO energy conditions: the relative frac-of-max AND the
        # frame's own measured noise floor (med + 3*MAD -- the k=3 the
        # noise_floor module records for this gate).  A channel can
        # clear a quarter of a hot frame's max while sitting inside
        # that frame's background noise.
        # [FIX-4] the floor is PER-CHANNEL (each (theta, sf) plane's own
        # med+3MAD): a single global floor let one hot channel's spread
        # gate out every other channel, and on a uniformly hot fixture
        # it exceeded gmax itself (floor 1.9 > max 1.0 -> zero emissions
        # anywhere -- the degenerate half of the A4 test failure).
        from fixed_features.noise_floor import measured_floor
        _floor_c = np.array(
            [[measured_floor(Eg[_it, _isf], 3.0)[2]
              for _isf in range(Eg.shape[1])]
             for _it in range(Eg.shape[0])], dtype=np.float64)
        energy_ok = ((Eg >= P.ENDSTOP_ENERGY_FRAC * gmax)
                     & (Eg >= _floor_c[:, :, None, None]))
        win = np.max(np.where(energy_ok, rel_best, -np.inf), axis=(0, 1))

        L_px = max(1.0, _kappa * 3.0)
        # the NMS window is in pixels on the OBJECT, so it is the flank length times the
        # frame's own scale (`_fe_scale` is 1.0 at the 256x256 reference).
        size = max(3, int(round(P.ENDSTOP_NMS_MULT * L_px * _fe_scale)))
        # [Audit] strict positivity: on a flat plateau win == 0 everywhere
        # satisfies >= the max filter and emitted z=0 detections with no
        # terminator contrast at all.
        peaks = (win > 0.0) & (win >= maximum_filter(win, size=size)) & energy_ok.any(axis=(0, 1))

        rim = int(round(P.ENDSTOP_RIM_FRAC * L_px))
        if rim > 0:
            peaks[:rim, :] = False
            peaks[-rim:, :] = False
            peaks[:, :rim] = False
            peaks[:, -rim:] = False

        emitted: List[Detection] = []
        n_theta = P.ORIENTATION_N_THETA
        nsf = len(sfs)
        ys, xs = np.nonzero(peaks)
        self._candidates_evaluated += len(ys)
        for y, x in zip(ys.tolist(), xs.tolist()):
            # [Audit] argmax over energy-qualified channels only (win
            # already masks with -inf; the raw rel_best argmax could
            # pick a low-energy channel with a higher ratio).
            channel = int(np.argmax(np.where(
                energy_ok[:, :, y, x], rel_best[:, :, y, x], -np.inf)))
            it, isf = divmod(channel, rel_best.shape[1])
            rel_s_v = float(rel_s[it, isf, y, x])
            rel_d_v = float(rel_d[it, isf, y, x])
            strength = max(rel_s_v, rel_d_v)
            if rel_d_v >= P.ENDSTOP_DOUBLE_RATIO * rel_s_v:
                ends = 0
            else:
                ends = 2 if int(side[it, isf, y, x]) > 0 else 1

            # [B7] bins through the ENDSTOPPED unit table (POPULATION_
            # SLOTS); the ends slot is a lookup_key categorical and
            # keeps its direct assignment above.
            _es_spec = _ENDSTOPPED_SPEC
            theta_bin = quantise(_es_spec["theta"],
                                 (it / max(len(thetas), 1)) * math.pi)
            sf_bin = quantise(_es_spec["sf"], isf / max(nsf - 1, 1))
            strength_bin = quantise(_es_spec["strength"],
                                    clamp(strength, 0.0, 1.0))

            syn = hash_64(
                serialize_tuple([
                    serialize_int(y),
                    serialize_int(x),
                    serialize_int(it),
                    serialize_int(isf),
                ])
            )
            if anchor_positions is not None and isinstance(anchor_positions, dict):
                anchor_positions[syn] = (float(x), float(y))

            _es_slots = (
                float(theta_bin),
                float(sf_bin),
                float(ends),
                float(strength_bin),
            )
            # [GRADED POPULATION] Built from the CONTINUOUS measurements: the
            # terminator's orientation (in radians), the scale index
            # (normalised), the SIGNED open side (-1 open toward -a, +1
            # toward +a, 0 no end) and the end-stop strength. The bins stay
            # the lookup key.
            _es_pop = population_from_values(
                "ENDSTOPPED",
                ((it / max(len(thetas), 1)) * math.pi,
                 (isf / max(nsf - 1, 1)),
                 (0.0 if ends == 0 else (1.0 if ends == 2 else -1.0)),
                 float(clamp(strength, 0.0, 1.0))))
            emitted.append(
                Detection(
                    k="EndStopped",
                    source_layer=0,
                    scale=0,
                    sigma=TypedSignature(
                        kind="CANONICAL",
                        class_="ENDSTOPPED",
                        relation="LINE_TERMINATION",
                        quantized=_es_slots,
                        population=_es_pop,
                    ),
                    alpha=syn,
                    z=strength,
                    t=t,
                    rho=(("entity", syn, 0, "+"),),
                )
            )
        self._emitted_total += len(emitted)
        return emitted

    def get_diagnostics(self) -> Dict[str, int]:
        return {
            "candidates_evaluated": self._candidates_evaluated,
            "emitted_total": self._emitted_total,
        }


```
