"""Coarse-to-fine settling of image detections."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional

import parameters as P
from concept_graph import ConceptStatus


@dataclass(frozen=True)
class Hypothesis:
    """One active top-down hypothesis for the settle iteration.

    Frozen: hypotheses are compared across iterations by value in
    `_hyp_stability`, so a mutated instance would make the stability test
    depend on iteration order rather than content.
    """

    concept_id: int
    signature: Any
    envelope_boxes: tuple
    activation: float
    # [B.48] The lens this hypothesis attends to. Required for
    # feature_attention_gain: with no lens name the helper returns {} and
    # attention silently does nothing while appearing to be wired (the
    # draft's own BLOCKER note). Defaults to None so existing positional
    # construction is unaffected.
    primary_lens: Optional[str] = None


@dataclass(frozen=True)
class _FrameAnchors:
    entity_indices: range
    t: int = 0  # coarse fragments are used only as concept priors


class SettleLoop:
    """Refine the fine-scale detections without updating presence twice."""

    def __init__(self, cg):
        from lenses.base import LensExecutor

        self.cg = cg
        self.lenses = LensExecutor()
        self._match_cache: dict = {}

    def step(self, t, obs, *, anchor_positions=None):
        self._match_cache.clear()
        coarse_obs = obs.at_scale(P.PYRAMID_N_LEVELS - 1)
        coarse_priority = set()
        if coarse_obs is not obs and coarse_obs is not None:
            coarse_anchors = _FrameAnchors(range(coarse_obs.num_atoms()))
            # Coarse measurements use their own coordinates, never the fine map.
            coarse = self.lenses.run_all(coarse_anchors, coarse_obs, t - 1,
                                         update_homeostasis=False, anchor_positions={})
            coarse_priority = self._concepts_hit(coarse)

        anchors = _FrameAnchors(range(obs.num_atoms()), t)
        prev_hyps: List[Hypothesis] = []
        prev_dets: set = set()
        detections: set = set()
        gain: dict[Any, float] = {}
        for iteration in range(P.SETTLE_MAX_ITERS):
            detections = set(self.lenses.run_all(
                anchors, obs, t, gain_by_anchor=gain if iteration else None,
                update_homeostasis=iteration == 0, anchor_positions=anchor_positions))
            hyps = self._extract_hypotheses(detections, source_obs=obs,
                                            source_scale=1, priority_ids=coarse_priority)
            gain = (self._compute_top_down_gain(hyps, obs, anchor_positions, detections)
                    if iteration < P.SETTLE_MAX_ITERS - 1 and hyps else {})
            if (iteration > 0 and _hyp_stability(prev_hyps, hyps) > 1.0 - P.SETTLE_STABILITY_EPS
                    and _det_stability(prev_dets, detections) > 1.0 - P.SETTLE_STABILITY_EPS):
                break
            prev_hyps, prev_dets = hyps, detections
        return detections

    def _extract_hypotheses(self, D_raw, source_obs, source_scale,
                            priority_ids=None):
        """Active concepts evidenced by `D_raw` -> ranked hypotheses.

        `priority_ids` (from the coarse pass) nudges activation; it does
        NOT contribute boxes.
        """
        priority = set(priority_ids or ())
        hyps: List[Hypothesis] = []
        for cid, c in self.cg.concepts.items():
            if c.status not in (ConceptStatus.CRYSTALLIZED,
                                ConceptStatus.STABLE):
                continue
            if c.dormant or c.soft_dormant or c.provisional:
                continue
            matching = [d for d in D_raw
                        if self._matches_concept_cached(d, c)]
            if not matching:
                continue
            # Sort/cap BEFORE building boxes, so the box list is bounded
            # by HYPOTHESIS_MAX_BOXES too (activation alone was bounded
            # in the superseded order -- the unbounded-box case).
            matching.sort(key=lambda d: -d.z)
            matching = matching[:P.HYPOTHESIS_MAX_BOXES]
            boxes = []
            for d in matching:
                pos = None
                if hasattr(source_obs, "get_region_centroid_by_anchor"):
                    pos = source_obs.get_region_centroid_by_anchor(d.alpha)
                if pos is None:
                    continue
                x = pos[0] * source_scale
                y = pos[1] * source_scale
                pad = 8.0 * source_scale
                boxes.append((x - pad, y - pad, x + pad, y + pad))
            if not boxes:
                continue
            activation = max(d.z for d in matching)
            if cid in priority:
                # Draft literal 1.2 (no new parameter is added by this
                # step; promoting it to parameters.py is its own change).
                activation *= 1.2
            hyps.append(
                Hypothesis(cid, c.sigma, tuple(boxes), activation))
        hyps.sort(key=lambda h: (-h.activation, h.concept_id))
        return hyps[:P.SETTLE_TOP_K]

    def _compute_top_down_gain(self, hyps, obs, anchor_positions, all_dets=None):
        """Compute laminar top-down attentional gain from hypotheses.

        For each hypothesis, extract the dominant lens/signature that
        evidences it, and generate a gain field over anchors that match
        that lens/signature. This implements B.48 dimension-specific
        feature-based attention in the laminar recurrence pathway.
        """
        if not hyps or not anchor_positions:
            return {}

        # Collect attended (lens, signature) pairs from top hypotheses
        attended_pairs = []
        for h in hyps[:P.SETTLE_TOP_K]:
            # The concept's evidence_registry contains (idx, sig, fam, layer, scale, anchor)
            for entry in self.cg.concepts.get(h.concept_id, type('', (), {'evidence_registry': []})()).evidence_registry:
                _idx, sig, _fam, layer, _scale, _anchor = entry
                if layer == 0 and hasattr(sig, 'quantized'):
                    attended_pairs.append((sig.quantized, sig.class_))
                    break  # one representative per hypothesis

        if not attended_pairs:
            return {}

        # Aggregate gain across hypotheses (max pooling)
        gain_by_anchor = {}
        # Build lens->detections map for efficient lookup
        detections_by_lens = {}
        if all_dets:
            for d in all_dets:
                if d.k not in detections_by_lens:
                    detections_by_lens[d.k] = []
                detections_by_lens[d.k].append(d)

        for anchor, pos in anchor_positions.items():
            if not pos or len(pos) < 2:
                continue
            max_gain = 0.0
            for attended_quantized, attended_class in attended_pairs:
                # Find detections at this anchor matching the attended class
                matching_dets = detections_by_lens.get(attended_class, [])
                if not matching_dets:
                    continue
                # Use feature_attention_gain for this lens
                gain = feature_attention_gain(
                    matching_dets,
                    attended_class,
                    attended_quantized,
                    beta=P.ATTENTION_BETA_FEAT * 0.5  # reduced for top-down
                )
                if anchor in gain:
                    max_gain = max(max_gain, gain[anchor])
            if max_gain > 0.0:
                gain_by_anchor[anchor] = max_gain

        return gain_by_anchor

    def _matches_concept_cached(self, d, c):
        key = (c.id, hash(d))
        cached = self._match_cache.get(key)
        if cached is not None:
            return cached
        result = _matches_concept(d, c)
        self._match_cache[key] = result
        return result

    def _concepts_hit(self, D_raw):
        """Concept ids evidenced by `D_raw`, regardless of position.

        Method, not module function: the settle loop calls it as
        `self._concepts_hit`, and at module scope that is an
        AttributeError on the first coarse pass.
        """
        out = set()
        for cid, c in self.cg.concepts.items():
            if c.status not in (ConceptStatus.CRYSTALLIZED,
                                ConceptStatus.STABLE):
                continue
            if c.dormant or c.soft_dormant or c.provisional:
                continue
            for d in D_raw:
                if self._matches_concept_cached(d, c):
                    out.add(cid)
                    break
        return out


def feature_attention_gain(prev_detections, attended_lens, attended_value,
                           beta=None):
    """[B.48] Dimension-specific feature-based attention.

    The tuning curve of a lens is its signature; attending to a value V
    of lens L boosts only detections whose lens == L. Others untouched
    (Reynolds & Heeger 2009). Corrects B.32/B.41, which compared raw
    quantized vectors across lenses: a Texture signature that happens to
    correlate with an attended Color vector is NOT boosted.

    Returns {alpha: gain} -- the live `gain_by_anchor` shape of
    LensExecutor.run_all, so adoption needs no new interface.
    """
    if attended_lens is None or attended_value is None:
        return {}
    beta = P.ATTENTION_BETA_FEAT if beta is None else beta
    target = tuple(float(x) for x in attended_value)
    tn = math.sqrt(sum(x * x for x in target)) + P.EPSILON
    out = {}
    for d in prev_detections:
        if d.k != attended_lens:
            continue
        sig = getattr(d.sigma, "quantized", None)
        if sig is None or len(sig) != len(target):
            continue
        sn = math.sqrt(sum(x * x for x in sig)) + P.EPSILON
        cos = sum(a * b for a, b in zip(sig, target)) / (sn * tn)
        if cos <= 0.0:
            continue
        out[d.alpha] = beta * min(1.0, cos)
    return out


def _matches_concept(d, c):
    """Signature-level match against the concept's layer-0 evidence."""
    from core.node_similarity import _sig_compatible
    from core.node_similarity import _sig_similarity
    for entry in c.evidence_registry:
        _idx, sig, _fam, layer, _scale, _anchor = entry
        if layer != 0:
            continue
        if d.sigma == sig:
            return True
        if _sig_compatible(d.sigma, sig):
            if _sig_similarity(d.sigma, sig) >= P.HYPOTHESIS_MATCH_MIN:
                return True
    return False


def _build_boxes(hyps):
    """Union of hypothesis boxes, or None when nothing survived.

    Returns None -- never () -- when empty: `_emit` branches on
    `mask_boxes is not None`, and an empty tuple passes that test, which
    would silently drop the per-lens detection cap for that iteration.
    """
    if not hyps:
        return None
    boxes = []
    for h in hyps:
        boxes.extend(h.envelope_boxes)
    return tuple(boxes) if boxes else None


def _object_envelope(hyps):
    if not hyps:
        return None
    xs0, ys0, xs1, ys1 = [], [], [], []
    for h in hyps:
        for (x0, y0, x1, y1) in h.envelope_boxes:
            xs0.append(x0)
            ys0.append(y0)
            xs1.append(x1)
            ys1.append(y1)
    if not xs0:
        return None
    return (min(xs0), min(ys0), max(xs1), max(ys1))


def _hyp_stability(prev, curr):
    if not prev and not curr:
        return 1.0
    if not prev or not curr:
        return 0.0
    a = {h.concept_id for h in prev}
    b = {h.concept_id for h in curr}
    return len(a & b) / max(len(a | b), 1)


def _det_stability(prev, curr):
    if not prev and not curr:
        return 1.0
    a = {hash(d) for d in prev}
    b = {hash(d) for d in curr}
    return len(a & b) / max(len(a | b), 1)
